"""Tiny configurable decoder-only GPT for P5 micro-ablations.

Knobs (relative to the Month 08 baseline):
    n_kv_heads     : GQA / MQA / MHA (must divide n_head)
    qk_norm        : RMSNorm on Q and K per head before RoPE
    rope_mode      : "all"   -> RoPE in every layer
                     "irope" -> 3 RoPE layers + 1 NoPE layer per 4-layer cycle
                                (mimics Llama 4 iRoPE's RoPE/NoPE interleaving;
                                 the chunked-attention part is NOT modelled)
    sliding_window : 0 = full causal attention; w > 0 = attend only to the
                     previous w tokens (including self)

Only torch/numpy/stdlib. float32 everywhere (no float64); device helper picks
mps > cuda > cpu. No CUDA-only APIs and no torch.compile.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

IROPE_ROPE_PER_CYCLE = 3
IROPE_CYCLE = 4


def get_device(preferred: str | None = None) -> torch.device:
    """Pick mps if available, else cuda, else cpu (or an explicit device)."""
    if preferred:
        return torch.device(preferred)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def rope_layer_flags(n_layer: int, rope_mode: str) -> list[bool]:
    """True = apply RoPE in that layer; False = NoPE layer.

    "irope" follows Llama 4's 3:1 pattern: 3 RoPE layers then 1 NoPE layer,
    repeating. For 4 layers this is [True, True, True, False].
    """
    if rope_mode == "all":
        return [True] * n_layer
    if rope_mode == "irope":
        return [((i + 1) % IROPE_CYCLE) != 0 for i in range(n_layer)]
    raise ValueError(f"unknown rope_mode {rope_mode!r}; choose 'all' or 'irope'")


@dataclass
class MicroConfig:
    vocab_size: int = 64
    n_layer: int = 4
    n_head: int = 4
    n_kv_heads: int = 2
    n_embd: int = 64
    block_size: int = 64
    dropout: float = 0.0
    tie_weights: bool = True
    qk_norm: bool = False
    rope_mode: str = "all"
    sliding_window: int = 0
    rope_base: float = 10000.0

    def __post_init__(self) -> None:
        if self.n_embd % self.n_head != 0:
            raise ValueError("n_embd must be divisible by n_head")
        if self.n_head % self.n_kv_heads != 0:
            raise ValueError("n_head must be divisible by n_kv_heads")
        if self.rope_mode not in ("all", "irope"):
            raise ValueError("rope_mode must be 'all' or 'irope'")
        if self.sliding_window < 0:
            raise ValueError("sliding_window must be >= 0")

    @property
    def head_dim(self) -> int:
        return self.n_embd // self.n_head

    def describe(self) -> str:
        kv = "MHA" if self.n_kv_heads == self.n_head else ("MQA" if self.n_kv_heads == 1 else "GQA")
        parts = [
            f"L{self.n_layer}", f"H{self.n_head}", f"KV{self.n_kv_heads}({kv})",
            f"d{self.n_embd}", f"rope={self.rope_mode}", f"qk_norm={self.qk_norm}",
            f"window={self.sliding_window or 'full'}",
        ]
        return " ".join(parts)


def kv_cache_bytes_per_token(cfg: MicroConfig, dtype_bytes: int = 2) -> int:
    """Standard K/V cache bytes per token: 2 * L * n_kv_heads * head_dim * bytes."""
    return 2 * cfg.n_layer * cfg.n_kv_heads * cfg.head_dim * dtype_bytes


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * rms * self.weight


class QKNorm(nn.Module):
    """Per-head RMSNorm on Q/K (learnable weight shared across heads)."""

    def __init__(self, head_dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(head_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * rms * self.weight


def precompute_rope(seq_len: int, head_dim: int, base: float = 10000.0, device=None):
    """Return (cos, sin), each (seq_len, head_dim // 2). Split-half convention."""
    half = head_dim // 2
    if half == 0:
        raise ValueError("head_dim must be >= 2")
    inv_freq = 1.0 / (base ** (torch.arange(0, half, dtype=torch.float32, device=device) / half))
    pos = torch.arange(seq_len, dtype=torch.float32, device=device)
    freqs = torch.outer(pos, inv_freq)
    return torch.cos(freqs), torch.sin(freqs)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x: (B, H, T, head_dim); cos/sin: (T, head_dim // 2)."""
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    cos = cos[None, None, :, :]
    sin = sin[None, None, :, :]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


def build_attn_mask(T: int, sliding_window: int, device) -> torch.Tensor:
    """Boolean mask where True = blocked. Causal, optionally windowed.

    sliding_window = w keeps positions j with i - w + 1 <= j <= i (w tokens).
    """
    mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=device), diagonal=1)
    if sliding_window > 0:
        too_old = torch.tril(torch.ones(T, T, dtype=torch.bool, device=device), diagonal=-sliding_window)
        mask = mask | too_old
    return mask


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: MicroConfig, use_rope: bool = True):
        super().__init__()
        self.cfg = cfg
        self.use_rope = use_rope
        self.n_rep = cfg.n_head // cfg.n_kv_heads
        self.q_dim = cfg.n_head * cfg.head_dim
        self.kv_dim = cfg.n_kv_heads * cfg.head_dim
        self.c_attn = nn.Linear(cfg.n_embd, self.q_dim + 2 * self.kv_dim, bias=False)
        self.c_proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=False)
        self.q_norm = QKNorm(cfg.head_dim) if cfg.qk_norm else None
        self.k_norm = QKNorm(cfg.head_dim) if cfg.qk_norm else None
        self.attn_dropout = nn.Dropout(cfg.dropout)
        self.resid_dropout = nn.Dropout(cfg.dropout)
        self._rope_cache: dict = {}

    def _rope(self, T: int, device):
        key = (T, device)
        if key not in self._rope_cache:
            self._rope_cache[key] = precompute_rope(T, self.cfg.head_dim, self.cfg.rope_base, device=device)
        return self._rope_cache[key]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        hd = self.cfg.head_dim
        q, k, v = self.c_attn(x).split([self.q_dim, self.kv_dim, self.kv_dim], dim=-1)
        q = q.view(B, T, self.cfg.n_head, hd).transpose(1, 2)
        k = k.view(B, T, self.cfg.n_kv_heads, hd).transpose(1, 2)
        v = v.view(B, T, self.cfg.n_kv_heads, hd).transpose(1, 2)

        if self.q_norm is not None:
            q = self.q_norm(q)
            k = self.k_norm(k)
        if self.use_rope:
            cos, sin = self._rope(T, x.device)
            q = apply_rope(q, cos, sin)
            k = apply_rope(k, cos, sin)
        if self.n_rep > 1:
            k = k.repeat_interleave(self.n_rep, dim=1)
            v = v.repeat_interleave(self.n_rep, dim=1)

        att = (q @ k.transpose(-2, -1)) / math.sqrt(hd)
        mask = build_attn_mask(T, self.cfg.sliding_window, x.device)
        att = att.masked_fill(mask, float("-inf"))
        att = F.softmax(att, dim=-1)
        att = self.attn_dropout(att)
        y = att @ v
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_dropout(self.c_proj(y))


class MLP(nn.Module):
    def __init__(self, cfg: MicroConfig):
        super().__init__()
        hidden = int(8 * cfg.n_embd / 3)
        hidden = (hidden + 7) // 8 * 8  # round up to a multiple of 8
        self.w1 = nn.Linear(cfg.n_embd, hidden, bias=False)
        self.w3 = nn.Linear(cfg.n_embd, hidden, bias=False)
        self.w2 = nn.Linear(hidden, cfg.n_embd, bias=False)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.w2(F.silu(self.w1(x)) * self.w3(x)))


class Block(nn.Module):
    def __init__(self, cfg: MicroConfig, use_rope: bool = True):
        super().__init__()
        self.ln1 = RMSNorm(cfg.n_embd)
        self.attn = CausalSelfAttention(cfg, use_rope=use_rope)
        self.ln2 = RMSNorm(cfg.n_embd)
        self.mlp = MLP(cfg)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class MicroGPT(nn.Module):
    def __init__(self, cfg: MicroConfig):
        super().__init__()
        self.cfg = cfg
        self.rope_flags = rope_layer_flags(cfg.n_layer, cfg.rope_mode)
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList(
            [Block(cfg, use_rope=flag) for flag in self.rope_flags]
        )
        self.ln_f = RMSNorm(cfg.n_embd)
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        if cfg.tie_weights:
            self.lm_head.weight = self.tok_emb.weight
        self.apply(self._init_weights)
        # GPT-2 style scaled residual projections.
        for name, p in self.named_parameters():
            if name.endswith("c_proj.weight") or name.endswith("w2.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layer))

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None):
        B, T = idx.shape
        if T > self.cfg.block_size:
            raise ValueError(f"sequence length {T} exceeds block_size {self.cfg.block_size}")
        x = self.drop(self.tok_emb(idx))
        for block in self.blocks:
            x = block(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    def num_params(self, non_embedding: bool = False) -> int:
        n = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n -= self.tok_emb.weight.numel()
        return n


class TinyCorpus:
    """Deterministic procedural 'copy the code' corpus (offline, no downloads).

    Each sequence of length seq_len starts with code_len random code tokens
    drawn from [0, alphabet), followed by the same code repeated cyclically:
        x[t] = x[t - code_len]   for t >= code_len
    so predicting x[t+1] for t >= code_len - 1 requires copying the token
    exactly code_len positions back. Repeated tokens inside the code make pure
    content matching ambiguous: relative position (RoPE) and a receptive field
    of at least code_len positions (full attention vs small sliding window)
    matter.

    A fresh TinyCorpus(seed=S) yields the exact same batch order every time,
    which is what makes arm comparisons fair.
    """

    def __init__(self, vocab_size: int = 64, seq_len: int = 64, code_len: int = 12,
                 alphabet: int = 16, seed: int = 0):
        if alphabet > vocab_size:
            raise ValueError("alphabet must be <= vocab_size")
        if code_len < 1 or seq_len < 2:
            raise ValueError("code_len >= 1 and seq_len >= 2 required")
        self.vocab_size = vocab_size
        self.seq_len = seq_len
        self.code_len = code_len
        self.alphabet = alphabet
        self.seed = seed
        self.rng = np.random.default_rng(seed)

    def _batch_tensors(self, batch_size: int):
        code = self.rng.integers(0, self.alphabet, size=(batch_size, self.code_len))
        reps = (self.seq_len + 1 + self.code_len - 1) // self.code_len
        seq = np.tile(code, (1, reps))[:, : self.seq_len + 1]
        x = torch.from_numpy(seq[:, :-1].astype(np.int64))
        y = torch.from_numpy(seq[:, 1:].astype(np.int64))
        return x, y

    def get_batch(self, batch_size: int, device="cpu"):
        x, y = self._batch_tensors(batch_size)
        return x.to(device), y.to(device)

    def get_eval_batches(self, n_batches: int, batch_size: int, device="cpu"):
        """Fixed eval set from an independent RNG stream (does not touch training order)."""
        ev = TinyCorpus(self.vocab_size, self.seq_len, self.code_len, self.alphabet,
                        seed=self.seed + 100_003)
        return [ev.get_batch(batch_size, device) for _ in range(n_batches)]


if __name__ == "__main__":
    cfg = MicroConfig()
    model = MicroGPT(cfg)
    print("default config:", cfg.describe())
    print("rope flags:", model.rope_flags)
    print(f"params: {model.num_params():,} (non-emb {model.num_params(non_embedding=True):,})")
    print(f"kv cache: {kv_cache_bytes_per_token(cfg):,} bytes/token (fp16)")
    device = get_device()
    print("device:", device)
    x = torch.randint(0, cfg.vocab_size, (2, cfg.block_size), device=device)
    logits, _ = model(x)
    print("logits shape:", tuple(logits.shape))
