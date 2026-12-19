"""
All models share one small backbone; only the memory layer changes.

  embedding -> N x [ LayerNorm -> memory layer -> residual -> LayerNorm -> MLP -> residual ] -> head

Memory layers:
  titans     Titans neural long-term memory (titans-pytorch NeuralMemory), one memory
  fastslow   two Titans memories side by side: a fast one (small chunk, frequent updates)
             and a slow one (large chunk, rare updates) -- our simplified multi-timescale
             memory, standing in for HOPE's Continuum Memory System
  deltanet   DeltaNet layer from flash-linear-attention (needs a CUDA GPU)

Titans-based layers get a short causal depthwise convolution before the memory (as in the
Titans paper). Without it a key token and its value token cannot be linked, since the memory
stores one association per token. DeltaNet has the same kind of convolution built in.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class ShortConv(nn.Module):
    """Causal depthwise 1D convolution: each position also sees the previous k-1 tokens."""

    def __init__(self, dim, k=4):
        super().__init__()
        self.k = k
        self.conv = nn.Conv1d(dim, dim, k, groups=dim)

    def forward(self, h):                       # h: (batch, seq, dim)
        h = F.pad(h.transpose(1, 2), (self.k - 1, 0))
        return self.conv(h).transpose(1, 2)


def _titans_memory(dim, chunk_size, depth=2, momentum=True, norm_residual=True, **nm_kwargs):
    # Defaults (depth 2, expansion 4, momentum on, LayerNorm+residual around the memory MLP)
    # are exactly the titans-pytorch defaults used in the main experiments.
    from titans_pytorch import NeuralMemory
    return NeuralMemory(dim=dim, chunk_size=chunk_size, momentum=momentum,
                        mem_model_norm_add_residual=norm_residual,
                        default_model_kwargs=dict(depth=depth, expansion_factor=4.), **nm_kwargs)


def _out(o):
    return o[0] if isinstance(o, tuple) else o


class TitansMem(nn.Module):
    def __init__(self, dim, chunk_size=4, **mem_kwargs):
        super().__init__()
        self.conv = ShortConv(dim)
        self.mem = _titans_memory(dim, chunk_size, **mem_kwargs)

    def forward(self, h):
        h = h + self.conv(h)
        return _out(self.mem(h))


class FastSlowTitansMem(nn.Module):
    """Simplified multi-timescale memory: fast + slow Titans memories, outputs mixed by a
    learned per-token gate. The slow memory writes once per `slow_chunk` tokens, so a burst
    of new data changes it less than the fast one."""

    def __init__(self, dim, fast_chunk=4, slow_chunk=16):
        super().__init__()
        self.conv = ShortConv(dim)
        self.fast = _titans_memory(dim, fast_chunk)
        self.slow = _titans_memory(dim, slow_chunk)
        self.gate = nn.Linear(dim, 1)

    def forward(self, h):
        h = h + self.conv(h)
        g = torch.sigmoid(self.gate(h))
        return g * _out(self.fast(h)) + (1 - g) * _out(self.slow(h))


class DeltaNetMem(nn.Module):
    def __init__(self, dim, num_heads=4):
        super().__init__()
        from fla.layers import DeltaNet
        # fused_recurrent works in float32; fla's default 'chunk' kernel (used for sequences
        # longer than 64 tokens) requires bfloat16, which a T4 GPU does not support well.
        self.mem = DeltaNet(hidden_size=dim, num_heads=num_heads, mode="fused_recurrent")

    def forward(self, h):
        return _out(self.mem(h))


MEMORIES = {"titans": TitansMem, "fastslow": FastSlowTitansMem, "deltanet": DeltaNetMem}

# Ablations of Titans' memory (final report). "linear" = one weight matrix, no LayerNorm/residual
# wrapper, so the memory is M(k) = W k. With momentum off as well, one Titans step is a delta-rule
# step (plus Titans' forgetting gate and chunked writes).
from functools import partial
MEMORIES.update({
    "titans_linear": partial(TitansMem, depth=1, norm_residual=False),
    "titans_nomom": partial(TitansMem, momentum=False),
    "titans_linear_nomom": partial(TitansMem, depth=1, norm_residual=False, momentum=False),
})

# Round 2: test the write strength. qk_rmsnorm normalizes keys (and queries), so with the
# mean-squared loss one step moves M(k) by 2*theta*(v - M(k)) and theta = 0.5 replaces the
# old value exactly. max_lr=10 lets the learned step size grow 10x without key normalization.
MEMORIES.update({
    "titans_linear_nomom_qknorm": partial(TitansMem, depth=1, norm_residual=False, momentum=False,
                                          qk_rmsnorm=True),
    "titans_linear_nomom_lr10": partial(TitansMem, depth=1, norm_residual=False, momentum=False,
                                        default_step_transform_max_lr=10.),
    "titans_qknorm": partial(TitansMem, qk_rmsnorm=True),
})


class RecallModel(nn.Module):
    def __init__(self, memory, vocab, dim=128, n_layers=2):
        super().__init__()
        self.emb = nn.Embedding(vocab, dim)
        self.blocks = nn.ModuleList(
            nn.ModuleDict(dict(
                norm1=nn.LayerNorm(dim), mem=MEMORIES[memory](dim),
                norm2=nn.LayerNorm(dim),
                ff=nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim)),
            )) for _ in range(n_layers))
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, vocab)

    def forward(self, x):
        h = self.emb(x)
        for b in self.blocks:
            h = h + b["mem"](b["norm1"](h))
            h = h + b["ff"](b["norm2"](h))
        return self.head(self.norm(h))
