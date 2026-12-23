import math
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F

from model import GPT


def lr_at(step: int, total_steps: int, max_lr: float = 3e-3, warmup: int = 300, final_frac: float = 0.1) -> float:
    warm = min(1, step / warmup)                                                               # climbs 0 -> 1, then stays at 1
    decay = final_frac + (1 - final_frac) * 0.5 * (1 + math.cos(math.pi * step / total_steps)) # slides 1 -> 0.1 along a cosine
    # decay = 0.1 + 0.9 * 0.5 * (1 + math.cos(0.01))
    lr = max_lr * warm * decay
    return lr


def get_batch(data: np.ndarray, batch_size: int, ctx: int, device: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Cuts random windows out of the token stream for next-token prediction.

    Each window is `ctx + 1` consecutive ids. The input `x` is the window
    without its last id, and the target `y` is the window without its first
    id, so y[t] is the token that follows x[t].
    Example (ctx=4): window [5, 9, 2, 7, 1] -> x = [5, 9, 2, 7], y = [9, 2, 7, 1].

    Args:
        data: 1-D array of token ids, for example an np.memmap of uint16.
        batch_size: Number of windows to cut.
        ctx: Number of positions per window.
        device: Device the returned tensors are moved to, such as "cuda".

    Returns:
        A tuple (x, y). Both have shape (batch_size, ctx) and dtype int64.
    """

    ix = torch.randint(len(data)-ctx, (batch_size,))               # random start positions

    x_rows, y_rows = [], []
    for i in ix:
        chunk = torch.from_numpy(data[i:i+ctx+1].astype(np.int64)) # ctx+1 ids in one go
        x_rows.append(chunk[:ctx])                                 # all but the last id
        y_rows.append(chunk[1:])                                   # all but the first id

    x = torch.stack(x_rows) # (batch_size, ctx)
    y = torch.stack(y_rows) # (batch_size, ctx)

    return x.to(device), y.to(device)


def compute_loss(model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Computes the next-token cross-entropy loss for a batch.

    The model's scores for every position are laid out as one row per
    position, (B*T, vocab), and matched with one correct id per position,
    (B*T,). Cross-entropy then averages -ln(probability of the correct id).

    Args:
        model: Callable that maps ids (B, T) to logits (B, T, vocab).
        x: Input ids of shape (B, T).
        y: Correct next ids of shape (B, T).

    Returns:
        A scalar tensor: the mean loss over all B*T positions, in nats (pytorch uses ln).
    """

    logits = model(x)                              # (B, T) -> (B, T, vocab)
    logits = logits.reshape(-1, logits.shape[-1])  # (B, T, vocab) -> (B*T, vocab)
    y = y.reshape(-1)                              # (B, T) -> (B*T)

    return F.cross_entropy(logits, y)              # (B*T, vocab) and (B*T)


@torch.no_grad()
def evaluate(model: nn.Module, valid: np.ndarray, valid_chars: int, 
             ctx: int, device: str, batch: int = 128) -> tuple[float, float]:
    """Measures the model on held-out text, in order and without overlap.

    The validation tokens are cut into consecutive windows of `ctx` tokens,
    and the loss is averaged over every token. The loss is also converted to
    bits per character, which can be compared across tokenizers.

    Args:
        model: Callable that maps ids (B, T) to logits (B, T, vocab).
        valid: 1-D array of validation token ids.
        valid_chars: Number of characters of text that `valid` encodes.
        ctx: Window length.
        device: Device to run on, such as "cuda".
        batch: Number of windows evaluated at once.

    Returns:
        A tuple (nll, bpc): the mean loss in nats per token, and bits per character.
    """

    n = (len(valid) - 1) // ctx                                                   # whole windows, 1 id left for the last answer
    x = torch.from_numpy(valid[:n*ctx].astype(np.int64)).reshape(n, ctx)
    y = torch.from_numpy(valid[1:n*ctx+1].astype(np.int64)).reshape(n, ctx)

    total = 0.0                                                                   # sum of the loss over every token
    for i in range(0, n, batch):
        xb, yb = x[i:i+batch].to(device), y[i:i+batch].to(device)
        total += compute_loss(model, xb, yb).item() * yb.numel()                  # mean -> sum, so a smaller last chunk counts fairly

    nll = total / (n * ctx)                                                       # nats per token
    bpc = nll / math.log(2) / (valid_chars / len(valid))                          # bits per token / chars per token
    return nll, bpc


def train(steps: int) -> None:
    data = np.memmap("data/train512.bin", dtype=np.uint16, mode="r")
    valid = np.memmap("data/valid512.bin", dtype=np.uint16, mode="r")
    valid_chars = int(open("data/valid512.chars").read())
    model = GPT(512, 128, 64, 4, 4).to("cuda") # vocab, ctx, d, n_layers, n_heads
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, betas=(0.9, 0.95), weight_decay=0.01)

    for step in range(steps):

        lr = lr_at(step, steps)
        for group in opt.param_groups:
            group["lr"] = lr

        x, y = get_batch(data, 64, 128, "cuda")

        loss = compute_loss(model, x, y)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % 100 == 0:
            val_nll, val_bpc = evaluate(model, valid, valid_chars, 128, "cuda")
            print(f"step {step:5d}  lr {lr:.2e}  train {loss.item():.3f}  val {val_nll:.3f}  ({val_bpc:.3f} bits/char)")





if __name__ == "__main__":
    # data = np.array([50, 60, 70, 80, 90, 100, 110, 120, 130, 140])   # 1-D, len = 10
    # ix = torch.randint(len(data), (3,))     # 3 random positions, each from 0..9
    # print(ix)
    # for i in ix:
    #     print("start", int(i), "->", data[i : i + 5])     # cut 5 items (ctx = 4)

    train(300)