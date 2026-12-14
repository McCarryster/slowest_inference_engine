"""Tests for step 1 (src/prep.py).   .venv\\Scripts\\python tests/test_step1.py

Tests run in order and stop at the first failure, so you can build one function at a time.
"""
import os
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
os.chdir(ROOT)   # so data/... paths work from anywhere

import prep

EOT = "<|endoftext|>"
VOCAB = 512


def test_load_stories():
    raw = f"Tom said, “hi”.\n{EOT}\nIt’s fun.\n{EOT}\n{EOT}\nThis one is cut o"
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False) as f:
        f.write(raw)
    got = prep.load_stories(f.name)
    os.remove(f.name)
    assert got == ['Tom said, "hi".', "It's fun."], got


def test_split_words():
    got = prep.split_words("the cat.\nHi  5")
    assert got == ["the", " cat", ".", "\n", "Hi", " ", " 5"], got


def test_get_pair_counts():
    got = prep.get_pair_counts({(1, 2, 3): 2, (2, 3): 5})
    assert dict(got) == {(1, 2): 2, (2, 3): 7}, got


def test_merge_pair():
    assert prep.merge_pair((1, 2, 1, 2, 3), (1, 2), 9) == (9, 9, 3)
    assert prep.merge_pair((1, 1, 1), (1, 1), 9) == (9, 1), "merge left to right, no overlaps"
    assert prep.merge_pair((5,), (1, 2), 9) == (5,)


def test_tokenizer():
    stories = prep.load_stories("data/train_raw.txt")[:5000]
    held_out = prep.load_stories("data/valid.txt")[:200]
    t0 = time.time()
    tok = prep.train_bpe(stories, VOCAB)
    print(f"  trained in {time.time() - t0:.0f}s")

    chars = tokens = 0
    for s in held_out:
        ids = tok.encode(s)
        assert tok.decode(ids) == s, f"round trip failed:\n{s!r}\n{tok.decode(ids)!r}"
        assert all(0 < i < VOCAB for i in ids), "id out of range, or id 0 used for normal text"
        chars += len(s)
        tokens += len(ids)
    print(f"  {chars / tokens:.2f} chars per token")
    assert chars / tokens > 2.4, "merges are not compressing enough"


if __name__ == "__main__":
    for test in (test_load_stories, test_split_words, test_get_pair_counts, test_merge_pair, test_tokenizer):
        print(test.__name__)
        test()
        print("  PASS")
