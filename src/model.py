from typing import Any
import torch, torch.nn as nn, torch.nn.functional as F



class RMSNorm(nn.Module):
    """Root-mean-square normalization with a learned per-feature gain.

    Rescales each vector (the last axis) so its root-mean-square is 1, then
    multiplies by the learned gain `g`. Each token is normalized on its own.
    Example: [3, 4, 0, 0] -> rms 2.5 -> [1.2, 1.6, 0, 0].
    """

    def __init__(self, d: int) -> None:
        """Creates the gain parameter.

        Args:
            d: Size of the feature (last) axis.
        """

        super().__init__()
        self.g = nn.Parameter(torch.ones(d))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Normalizes the last axis of `x`.

        Args:
            x: Input of shape (..., d).

        Returns:
            Tensor of the same shape as `x`.
        """

        ms =x.pow(2).mean(-1, keepdim=True) # [3, 4, 0, 0] -> [6.25]
        rms = torch.sqrt(ms + 1e-5)          # [2.5]
        return (x / rms) * self.g            # [3, 4, 0, 0] -> [1.2, 1.6, 0, 0]


class Attention(nn.Module):
    """Multi-head causal self-attention.

    Each token takes a weighted average of the value vectors of itself and the
    tokens before it. The weights come from softmax(q . k / sqrt(head_dim)).
    Future positions are masked with -inf, so they get weight 0.

    Attributes:
        qkv: One matrix (d -> 3d) holding the query, key and value projections.
        proj: Output projection (d -> d) applied after the heads are joined.
        n_heads: Number of attention heads.
    """

    def __init__(self, d: int, n_heads: int) -> None:
        """Creates the projections.

        Args:
            d: Model width. Must be divisible by `n_heads`.
            n_heads: Number of attention heads.
        """

        super().__init__()
        self.qkv = nn.Linear(d, d*3, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.n_heads = n_heads

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Runs causal self-attention.

        Args:
            x: Input of shape (B, T, d): batch, tokens, model width.

        Returns:
            Tensor of shape (B, T, d). Output at position t depends only on
            positions 0..t.
        """

        B, T, d = x.shape                               # Batch, Tokens, dimension
        out = self.qkv(x)                               # Make Q, K, V
        q, k, v = out.chunk(3, dim=-1)                  # Cut d in 3

        q = q.view(B, T, self.n_heads, d//self.n_heads).transpose(1, 2) # B, h, T, hd
        k = k.view(B, T, self.n_heads, d//self.n_heads).transpose(1, 2) # B, h, T, hd
        v = v.view(B, T, self.n_heads, d//self.n_heads).transpose(1, 2) # B, h, T, hd

        hd = d // self.n_heads
        scores = (q @ k.transpose(-1, -2)) / (hd**0.5)                     # Q*k^T / √(d_head)
        mask = torch.ones(T, T, dtype=torch.bool, device=x.device).triu(1) # triangle upper
        scores = scores.masked_fill(mask, float("-inf"))                   # for 0 softmax
        p = scores.softmax(-1)                                             # softmax(Q*k^T / √(d_head))
        y = p @ v                                                          # softmax(Q*k^T / √(d_head)) * V

        y = y.transpose(1, 2)  # B, h, T, hd -> B, T, h, hd
        y = y.reshape(B, T, d) # glue the heads back | B, T, h, hd -> B, T, d

        return self.proj(y)


class MLP(nn.Module):
    """Position-wise feed-forward network: widen, GELU, narrow.

    Works on each token separately (no mixing between tokens). There are no
    biases, so every layer is a pure multiply-and-sum, which keeps the
    human-computed version simple.

    Attributes:
        fc1: Widening layer (d -> mult * d).
        fc2: Narrowing layer (mult * d -> d).
    """

    def __init__(self, d: int, mult: int = 4) -> None:
        """Creates the two linear layers.

        Args:
            d: Model width.
            mult: Hidden width as a multiple of `d`.
        """

        super().__init__()
        # bias = False -> easier for human compute
        self.fc1 = nn.Linear(d, mult*d, bias=False) # widen
        self.fc2 = nn.Linear(mult*d, d, bias=False) # narrow back

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Applies fc1, the tanh-approximated GELU, then fc2.

        Args:
            x: Input of shape (..., d).

        Returns:
            Tensor of the same shape as `x`.
        """

        x = self.fc1(x)
        x = F.gelu(x, approximate="tanh") # cheaper version of gelu (approximates)
        x = self.fc2(x)
        return x


class Block(nn.Module):
    """One pre-norm transformer layer.

    x = x + attention(norm(x)), then x = x + mlp(norm(x)). The additions are
    residual connections: each sub-layer only adds a correction to `x`.

    Attributes:
        norm1: Norm applied before attention.
        norm2: Norm applied before the MLP.
        attn: Causal self-attention.
        mlp: Feed-forward network.
    """

    def __init__(self, d: int, n_heads: int) -> None:
        """Creates the norms, attention and MLP.

        Args:
            d: Model width.
            n_heads: Number of attention heads.
        """
        super().__init__()
        self.norm1 = RMSNorm(d)
        self.norm2 = RMSNorm(d)
        self.attn = Attention(d, n_heads)
        self.mlp = MLP(d, mult=4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Runs attention then the MLP, each with a residual connection.

        Args:
            x: Input of shape (B, T, d).

        Returns:
            Tensor of shape (B, T, d).
        """
        x = x + self.attn(self.norm1(x)) # norm1 -> attention -> residual connection
        x = x + self.mlp(self.norm2(x))  # norm2 -> mlp -> residual connection
        return x


class GPT(nn.Module):
    """Small decoder-only transformer language model.

    Token ids -> token + position embeddings -> `n_layers` Blocks -> final norm
    -> logits. The output layer reuses the token embedding matrix (weight
    tying), so there is no separate (vocab, d) output matrix.

    Attributes:
        tok_emb: Token embedding table, shape (vocab, d). Also the output layer.
        pos_emb: Position embedding table, shape (ctx, d).
        blocks: The stack of transformer Blocks.
        norm: Final RMSNorm before the output layer.
    """

    def __init__(self, vocab: int, ctx: int, d: int, n_layers: int, n_heads: int) -> None:
        """Creates the embeddings, blocks and final norm.

        Args:
            vocab: Number of token ids.
            ctx: Context length: the most tokens the model can read at once.
            d: Model width.
            n_layers: Number of Blocks.
            n_heads: Attention heads per Block.
        """

        super().__init__()
        self.tok_emb = nn.Parameter(torch.randn(vocab, d) * 0.02) # gpt2 style init
        self.pos_emb = nn.Parameter(torch.randn(ctx, d) * 0.02)   # max context length
        self.blocks = nn.ModuleList([Block(d, n_heads) for _ in range(n_layers)])
        self.norm = RMSNorm(d)
    
    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        """Computes next-token logits for every position.

        Args:
            idx: Token ids of shape (B, T), with T <= ctx.

        Returns:
            Logits of shape (B, T, vocab). Entry [b, t] scores every possible
            token that could come after position t. Position t only sees
            tokens 0..t.
        """

        B, T = idx.shape           # unpack token ids
        x = self.tok_emb[idx]      # B, T, d
        x = x + self.pos_emb[:T]   # add positional info

        for block in self.blocks:  # run through every block
            x = block(x)

        x = self.norm(x)           # final norm

        return x @ self.tok_emb.T  # (B, T, d) @ (d, vocab) -> (B, T, vocab)


if __name__ == "__main__":
    att = Attention(512, 2)
    att(torch.randn(2, 5, 512))