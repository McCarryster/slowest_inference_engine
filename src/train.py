import numpy as np
import torch


def get_batch(data: np.ndarray, batch_size: int, ctx: int, device: str) -> tuple[torch.Tensor, torch.Tensor]:
    ix = torch.randint(len(data)-ctx, (batch_size,))               # random start positions

    x_rows, y_rows = [], []
    for i in ix:
        chunk = torch.from_numpy(data[i:i+ctx+1].astype(np.int64)) # ctx+1 ids in one go
        x_rows.append(chunk[:ctx])                              # all but the last id
        y_rows.append(chunk[1:])                          # all but the first id

    x = torch.stack(x_rows) # (batch_size, ctx)
    y = torch.stack(y_rows) # (batch_size, ctx)
    return x.to(device), y.to(device)


if __name__ == "__main__":
    data = np.array([50, 60, 70, 80, 90, 100, 110, 120, 130, 140])   # 1-D, len = 10
    ix = torch.randint(len(data), (3,))     # 3 random positions, each from 0..9
    print(ix)
    for i in ix:
        print("start", int(i), "->", data[i : i + 5])     # cut 5 items (ctx = 4)