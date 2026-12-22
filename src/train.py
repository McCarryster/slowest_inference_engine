import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F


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

    ix =torch.randint(len(data)-ctx, (batch_size,))               # random start positions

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




if __name__ == "__main__":
    data = np.array([50, 60, 70, 80, 90, 100, 110, 120, 130, 140])   # 1-D, len = 10
    ix = torch.randint(len(data), (3,))     # 3 random positions, each from 0..9
    print(ix)
    for i in ix:
        print("start", int(i), "->", data[i : i + 5])     # cut 5 items (ctx = 4)