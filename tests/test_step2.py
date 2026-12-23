"""Tests for step 2 (src/model.py).   .venv\\Scripts\\python tests/test_step2.py

Tests run in order and stop at the first failure, so you can build one piece at a time.
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
os.chdir(ROOT)

import torch

import model


def test_rmsnorm():
    norm = model.RMSNorm(4)
    assert [n for n, _ in norm.named_parameters()] == ["g"], "one learned parameter, called g"
    assert torch.equal(norm.g, torch.ones(4)), "g starts as all ones"

    got = norm(torch.tensor([3.0, 4.0, 0.0, 0.0]))
    assert torch.allclose(got, torch.tensor([1.2, 1.6, 0.0, 0.0]), atol=1e-4), got

    # each vector on the last axis is normalized on its own
    x = torch.tensor([[3.0, 4.0, 0.0, 0.0], [30.0, 40.0, 0.0, 0.0]])
    got = norm(x)
    assert got.shape == (2, 4), got.shape
    assert torch.allclose(got[0], got[1], atol=1e-4), got

    with torch.no_grad():
        norm.g.fill_(2.0)
    assert torch.allclose(norm(x)[0], torch.tensor([2.4, 3.2, 0.0, 0.0]), atol=1e-4), "multiply by g"

    assert torch.isfinite(norm(torch.zeros(4))).all(), "all-zero input must not give nan"


def test_attention():
    torch.manual_seed(0)
    d, heads = 8, 2
    att = model.Attention(d, heads)
    shapes = {n: tuple(p.shape) for n, p in att.named_parameters()}
    assert shapes == {"qkv.weight": (3 * d, d), "proj.weight": (d, d)}, shapes

    x = torch.randn(2, 5, d)
    got = att(x)
    assert got.shape == x.shape, got.shape

    # causal: changing a later token must not change earlier outputs
    x2 = x.clone()
    x2[:, 3:] = torch.randn(2, 2, d)
    assert torch.allclose(att(x2)[:, :3], got[:, :3], atol=1e-5), "a token can see the future"

    # same numbers as PyTorch's own attention when both use your weights
    ref = torch.nn.MultiheadAttention(d, heads, bias=False, batch_first=True)
    with torch.no_grad():
        ref.in_proj_weight.copy_(att.qkv.weight)
        ref.out_proj.weight.copy_(att.proj.weight)
    mask = torch.ones(5, 5, dtype=torch.bool).triu(1)
    want = ref(x, x, x, attn_mask=mask, need_weights=False)[0]
    assert torch.allclose(got, want, atol=1e-5), "output differs from PyTorch attention"


def test_mlp():
    d = 8
    mlp = model.MLP(d)
    shapes = {n: tuple(p.shape) for n, p in mlp.named_parameters()}
    assert shapes == {"fc1.weight": (4 * d, d), "fc2.weight": (d, 4 * d)}, shapes
    assert mlp(torch.randn(2, 5, d)).shape == (2, 5, d)

    # width 1, so the numbers can be checked by hand: x=1 -> *2 -> gelu -> *3
    tiny = model.MLP(1, mult=1)
    with torch.no_grad():
        tiny.fc1.weight.fill_(2.0)
        tiny.fc2.weight.fill_(3.0)
    got = tiny(torch.tensor([[1.0]])).item()
    assert abs(got - 5.8638) < 1e-4, f"{got} (expected 5.8638: gelu with approximate='tanh')"


def test_block():
    torch.manual_seed(0)
    blk = model.Block(8, 2)
    x = torch.randn(2, 5, 8)
    assert blk(x).shape == x.shape
    assert not torch.allclose(blk(x), x), "block does nothing"

    # residual connections: if every weight matrix is zero, the block must return x unchanged
    with torch.no_grad():
        for p in blk.parameters():
            if p.ndim == 2:
                p.zero_()
    assert torch.allclose(blk(x), x, atol=1e-6), "x + attention(...) and x + mlp(...): keep the original x"


def test_gpt():
    torch.manual_seed(0)
    vocab, ctx, d, layers, heads = 512, 128, 64, 4, 4
    gpt = model.GPT(vocab, ctx, d, layers, heads)
    n = sum(p.numel() for p in gpt.parameters())
    assert n == 238_144, f"{n} parameters, expected 238144 (tied embedding: no separate output matrix)"

    idx = torch.randint(0, vocab, (2, 7))
    logits = gpt(idx)
    assert logits.shape == (2, 7, vocab), logits.shape

    # untrained: should be close to a uniform guess, loss = ln(512) = 6.24
    loss = torch.nn.functional.cross_entropy(logits.reshape(-1, vocab), idx.reshape(-1))
    assert 6.0 < loss.item() < 6.6, f"initial loss {loss.item():.2f}; scale your initial weights down (std 0.02)"

    # causal through the whole model
    idx2 = idx.clone()
    idx2[:, 5:] = torch.randint(0, vocab, (2, 2))
    assert torch.allclose(gpt(idx2)[:, :5], logits[:, :5], atol=1e-5), "a token can see the future"


def test_get_batch():
    import numpy as np
    import train

    data = np.arange(1000, dtype=np.uint16)          # token i has id i, so the answers are easy to see
    x, y = train.get_batch(data, batch_size=4, ctx=16, device="cpu")
    assert x.shape == y.shape == (4, 16), (x.shape, y.shape)
    assert x.dtype == y.dtype == torch.int64, "ids must be int64 so they can index the embedding table"
    assert torch.equal(x + 1, y), "y must be x shifted by one token"
    assert torch.equal(x[:, 1:] - x[:, :-1], torch.ones(4, 15, dtype=torch.int64)), "x must be consecutive tokens"
    assert x.max() < 1000 and y.max() < 1000, "window ran past the end of the data"
    starts = {train.get_batch(data, 1, 16, "cpu")[0][0, 0].item() for _ in range(30)}
    assert len(starts) > 5, "windows must start at random positions"
    # the last possible window must work too
    last = {train.get_batch(np.arange(20, dtype=np.uint16), 1, 16, "cpu")[1][0, -1].item() for _ in range(200)}
    assert max(last) == 19, "the final token of the data is never used as a target"


def test_compute_loss():
    import math
    import train

    y = torch.tensor([[1, 2, 3], [4, 0, 1]])

    # a model that knows nothing: all scores equal -> loss = ln(vocab)
    got = train.compute_loss(lambda x: torch.zeros(2, 3, 5), y, y)
    assert got.ndim == 0, "the loss is a single number"
    assert abs(got.item() - math.log(5)) < 1e-5, got.item()

    # a model that is certain and right -> loss = 0
    right = torch.nn.functional.one_hot(y, 5).float() * 100
    assert train.compute_loss(lambda x: right, y, y).item() < 1e-5


def test_lr_at():
    import train

    lr = train.lr_at
    assert lr(0, 1000) == 0.0, "warm-up starts at 0"
    assert abs(lr(150, 10**6) - 1.5e-3) < 1e-6, "halfway through warm-up: about half of max_lr"
    assert abs(lr(300, 10**6) - 3e-3) < 1e-5, "end of warm-up: max_lr"
    assert abs(lr(5000, 10000) - 0.55 * 3e-3) < 1e-9, "halfway through training: 0.55 * max_lr"
    assert abs(lr(10000, 10000) - 0.1 * 3e-3) < 1e-9, "the end: 10% of max_lr"
    rates = [lr(s, 10000) for s in range(300, 10001, 100)]
    assert all(a >= b for a, b in zip(rates, rates[1:])), "must only go down after warm-up"


def test_evaluate():
    import math
    import numpy as np
    import train

    valid = np.arange(1001, dtype=np.uint16) % 512         # 1001 fake tokens
    uniform = lambda x: torch.zeros(*x.shape, 512)          # knows nothing: every score equal
    nll, bpc = train.evaluate(uniform, valid, 2002, 10, "cpu")
    assert abs(nll - math.log(512)) < 1e-4, f"nll {nll}, expected ln(512) = 6.238"
    # 2002 characters over 1001 tokens = 2 chars per token; 9 bits per token / 2 = 4.5 bits per char
    assert abs(bpc - 4.5) < 1e-3, f"bpc {bpc}, expected 4.5"

    # a model that is always right: loss 0, whatever the batch size
    def oracle(x):
        return torch.nn.functional.one_hot((x + 1) % 512, 512).float() * 100
    nll, bpc = train.evaluate(oracle, valid, 2002, 10, "cpu", batch=3)
    assert nll < 1e-4 and bpc < 1e-4, (nll, bpc)


if __name__ == "__main__":
    for test in (test_rmsnorm, test_attention, test_mlp, test_block, test_gpt, test_get_batch, test_compute_loss, test_lr_at, test_evaluate):
        print(test.__name__)
        test()
        print("  PASS")
