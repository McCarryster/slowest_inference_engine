import json
import os
import re
from collections import Counter

import numpy as np


EOT = "<|endoftext|>"
REPLACEMENTS = {"“": '"', "”": '"', "‘": "'", "’": "'", "—": "-", "–": "-", "…": "..."}


def normalize(text: str) -> str:
    """Convert text to plain ASCII.

    Fancy punctuation is mapped to its ASCII form, then every character other
    than newline and printable ASCII is removed.

    Args:
        text: Raw input text.

    Returns:
        The cleaned text."""

    for fancy, plain in REPLACEMENTS.items():
        text = text.replace(fancy, plain)
    return re.sub(r"[^\n -~]", "", text)          # " -~" is the printable range, space to tilde


def load_stories(path: str) -> list[str]:
    """Load clean stories from a TinyStories text file.

    The last piece of the file is dropped, because it is not followed by
    <|endoftext|> and may be cut off.

    Args:
        path: File with stories separated by <|endoftext|>.

    Returns:
        Non-empty, normalized stories with surrounding whitespace removed."""

    with open(path, encoding="utf-8", errors="ignore") as f:
        parts = normalize(f.read()).split(EOT)
    # the last piece has no <|endoftext|> after it: empty, or a story cut off by the partial download
    return [s.strip() for s in parts[:-1] if s.strip()]


def split_words(text: str) -> list[str]:
    """Split text into word-like pieces, GPT-2 style.

    A piece is a run of letters, digits or other symbols with an optional
    leading space, or a single whitespace character. No character is lost, so
    "".join(split_words(text)) == text.

    Args:
        text: Text to split.

    Returns:
        The pieces in their original order."""

    return re.findall(r" ?[A-Za-z]+| ?[0-9]+| ?[^A-Za-z0-9\s]+|\s", text)


def get_pair_counts(words: dict[tuple[int, ...], int]) -> Counter:
    """Count how often each pair of neighbouring token ids occurs.

    Args:
        words: Maps each word, as a tuple of token ids, to the number of times
            that word occurs.

    Returns:
        A Counter mapping each (left_id, right_id) pair to its total count."""

    counts = Counter()
    
    for word, w_count in words.items():
        for pair in zip(word, word[1:]):
            counts[pair] += w_count

    return counts


def merge_pair(seq: tuple[int, ...], pair: tuple[int, int], new_id: int) -> tuple[int, ...]:
    """Replace every occurrence of a pair in a word with a new token id.

    The word is scanned left to right and matches do not overlap.

    Args:
        seq: A word as a tuple of token ids.
        pair: The (left_id, right_id) pair to replace.
        new_id: Token id that stands for the merged pair.

    Returns:
        A new tuple with the pair replaced. It equals seq if the pair is absent."""

    out = []
    i = 0
    while i < len(seq):
        if seq[i:i+2] == pair:
            out.append(new_id)
            i += 2
        else:
            out.append(seq[i])
            i += 1

    return tuple(out)


def train_bpe(stories: list[str], vocab_size: int) -> "BPETokenizer":
    """Learn a BPE vocabulary and merge rules from stories.

    The vocabulary starts with <|endoftext|>, newline and printable ASCII. The
    most frequent neighbouring pair is then merged repeatedly.

    Args:
        stories: Normalized training stories.
        vocab_size: Target number of tokens. Training stops earlier if no pairs
            are left to merge.

    Returns:
        A BPETokenizer built from the learned vocabulary and merges."""

    # id -> text.  vocab[2]=" "  vocab[86]="t"   len = 97
    vocab = [EOT, "\n"] + [chr(c) for c in range(32, 127)]

    # text -> id.  {" ": 2, "a": 67, ..., "t": 86}
    char_to_id = {}
    for i, ch in enumerate(vocab):
        char_to_id[ch] = i

    # split_words("the cat the") -> ["the", " cat", " the"]
    # {"the": 1, " cat": 1, " the": 1}       "the" and " the" are different words
    counter = Counter()
    for story in stories:
        counter.update(split_words(story))

    # {(86,74,71): 1,  (2,69,67,86): 1,  (2,86,74,71): 1}
    words = {}
    for word, cnt in counter.items():
        key = tuple(char_to_id[ch] for ch in word) # "the" -> (86, 74, 71)
        words[key] = cnt

    merges = {}                                    # what we learn

    while len(vocab) < vocab_size:                          # 97 < 100, so 3 rounds
        counts = get_pair_counts(words)                     # count neighbouring pairs
        if not counts:                                      # nothing left to merge
            break

        best = max(counts, key=lambda pair: counts[pair])   # most frequent pair
        new_id = len(vocab)                                 # next free id
        merges[best] = new_id                               # remember the rule
        left, right = best
        vocab.append(vocab[left] + vocab[right])            # text of the new token

        new_words = {}
        for word, cnt in words.items():                     # rewrite every word
            new_key = merge_pair(word, best, new_id)
            new_words[new_key] = cnt
        words = new_words

    return BPETokenizer(vocab, merges)


class BPETokenizer:
    """Byte-pair-encoding tokenizer built from a vocabulary and merge rules."""

    def __init__(self, vocab: list[str], merges: dict[tuple[int, int], int]):
        """Store the vocabulary and merges.

        Args:
            vocab: vocab[id] is the text of that token.
            merges: Maps each (left_id, right_id) pair to its new id.
        """

        self.vocab = vocab
        self.merges = merges
        self.char_to_id = {ch: i for i, ch in enumerate(vocab)}
        self.cache = {}                 # word -> its token ids

    def encode(self, text: str) -> list[int]:
        """Convert text to token ids.

        Args:
            text: Normalized text.

        Returns:
            The token ids.
        """

        result = []
        for word in split_words(text):
            if word not in self.cache:
                self.cache[word] = self._encode_word(word)
            result.extend(self.cache[word])
        return result

    def _encode_word(self, word: str) -> tuple[int, ...]:
        """Apply the learned merges to one word.

        Args:
            word: One piece from split_words.

        Returns:
            The word's token ids.
        """

        ids = tuple(self.char_to_id[ch] for ch in word)
        while len(ids) > 1:
            pairs = list(zip(ids, ids[1:]))
            # the pair learned first has the smallest new id
            best = min(pairs, key=lambda p: self.merges.get(p, float("inf")))
            if best not in self.merges:
                break
            ids = merge_pair(ids, best, self.merges[best])
        return ids

    def decode(self, ids: list[int]) -> str:
        """Convert token ids back to text.

        Args:
            ids: Token ids.

        Returns:
            The decoded text.
        """
        
        return "".join(self.vocab[i] for i in ids)

    def save(self, path: str) -> None:
        """Write the vocabulary and merges to a JSON file.

        Args:
            path: Output file.
        """

        # JSON has no tuple keys, so each merge is stored as [left, right, new_id]
        merges = [[left, right, new_id] for (left, right), new_id in self.merges.items()]
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"vocab": self.vocab, "merges": merges}, f)

    @classmethod
    def load(cls, path: str) -> "BPETokenizer":
        """Read a tokenizer written by save.

        Args:
            path: JSON file.

        Returns:
            The tokenizer.
        """

        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        merges = {(left, right): new_id for left, right, new_id in data["merges"]}
        return cls(data["vocab"], merges)


def write_bin(tok: BPETokenizer, stories: list[str], path: str) -> None:
    """Encode stories into one file of uint16 token ids.

    Each story is followed by id 0 (<|endoftext|>).

    Args:
        tok: Trained tokenizer.
        stories: Normalized stories.
        path: Output file.
    """

    ids = []
    for story in stories:
        ids.extend(tok.encode(story))
        ids.append(0)
    np.array(ids, dtype=np.uint16).tofile(path)
    chars = sum(len(s) + 1 for s in stories)
    print(f"{path}: {len(ids):,} tokens, {chars / len(ids):.2f} chars per token")


def main() -> None:
    """Train the tokenizer and write the train and validation token files."""

    data = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
    train = load_stories(os.path.join(data, "train_raw.txt"))
    valid = load_stories(os.path.join(data, "valid.txt"))[:3000]

    tok = train_bpe(train[:60000], 512)
    tok.save(os.path.join(data, "tok512.json"))

    write_bin(tok, train, os.path.join(data, "train512.bin"))
    write_bin(tok, valid, os.path.join(data, "valid512.bin"))
    # character count of the validation text, needed to report bits per character
    with open(os.path.join(data, "valid512.chars"), "w") as f:
        f.write(str(sum(len(s) + 1 for s in valid)))


if __name__ == "__main__":
    main()
