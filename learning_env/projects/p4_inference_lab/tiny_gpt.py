"""Minimal GPT with KV-cache incremental decoding for the P4 inference lab.

Design choices are deliberately small and readable:
- Pre-LN RMSNorm, learned positional embeddings, SiLU MLP, GQA (n_kv_head <= n_head)
- float32 only; device auto picks mps > cuda > cpu
- forward(idx, past_kv=None, use_cache=False) -> (logits, new_past)
  new_past is a list of (k, v) per layer, each (B, n_kv_head, T_total, head_dim),
  stored BEFORE repeating KV heads, matching KV-cache accounting.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


def device_auto() -> torch.device:
    """Pick the best available device: Apple MPS > CUDA > CPU."""
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def sync_device(device: torch.device) -> None:
    """Wait for queued device work before/after wall-clock timing."""
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize()
    elif device.type == "mps" and hasattr(torch, "mps"):
        torch.mps.synchronize()


@dataclass
class TinyConfig:
    vocab_size: int = 64
    n_layer: int = 3
    n_head: int = 4
    n_kv_head: int = 2
    n_embd: int = 128
    block_size: int = 256
    mlp_mult: int = 4

    def __post_init__(self) -> None:
        if self.n_embd % self.n_head != 0:
            raise ValueError("n_embd must be divisible by n_head")
        if self.n_head % self.n_kv_head != 0:
            raise ValueError("n_head must be divisible by n_kv_head")

    @property
    def head_dim(self) -> int:
        return self.n_embd // self.n_head


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * rms * self.weight


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: TinyConfig):
        super().__init__()
        self.cfg = cfg
        self.n_rep = cfg.n_head // cfg.n_kv_head
        self.q_dim = cfg.n_head * cfg.head_dim
        self.kv_dim = cfg.n_kv_head * cfg.head_dim
        self.qkv = nn.Linear(cfg.n_embd, self.q_dim + 2 * self.kv_dim, bias=False)
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=False)

    def forward(self, x, past_kv=None, use_cache: bool = False):
        B, T, C = x.shape
        start = 0 if past_kv is None else past_kv[0].shape[2]
        q, k, v = self.qkv(x).split([self.q_dim, self.kv_dim, self.kv_dim], dim=-1)
        q = q.view(B, T, self.cfg.n_head, self.cfg.head_dim).transpose(1, 2)
        k = k.view(B, T, self.cfg.n_kv_head, self.cfg.head_dim).transpose(1, 2)
        v = v.view(B, T, self.cfg.n_kv_head, self.cfg.head_dim).transpose(1, 2)
        if past_kv is not None:
            k = torch.cat([past_kv[0], k], dim=2)
            v = torch.cat([past_kv[1], v], dim=2)
        new_past = (k, v) if use_cache else None
        T_total = k.shape[2]
        kr, vr = k, v
        if self.n_rep > 1:
            kr = k.repeat_interleave(self.n_rep, dim=1)
            vr = v.repeat_interleave(self.n_rep, dim=1)
        att = (q @ kr.transpose(-2, -1)) / math.sqrt(self.cfg.head_dim)
        if T > 1:
            qpos = torch.arange(start, start + T, device=x.device).unsqueeze(1)
            kpos = torch.arange(T_total, device=x.device).unsqueeze(0)
            att = att.masked_fill((kpos > qpos)[None, None], float("-inf"))
        att = F.softmax(att, dim=-1)
        y = (att @ vr).transpose(1, 2).contiguous().view(B, T, C)
        return self.proj(y), new_past


class Block(nn.Module):
    def __init__(self, cfg: TinyConfig):
        super().__init__()
        self.ln1 = RMSNorm(cfg.n_embd)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = RMSNorm(cfg.n_embd)
        hidden = cfg.mlp_mult * cfg.n_embd
        self.w1 = nn.Linear(cfg.n_embd, hidden, bias=False)
        self.w2 = nn.Linear(hidden, cfg.n_embd, bias=False)

    def forward(self, x, past_kv=None, use_cache: bool = False):
        a, kv = self.attn(self.ln1(x), past_kv, use_cache)
        x = x + a
        x = x + self.w2(F.silu(self.w1(self.ln2(x))))
        return x, kv


class TinyGPT(nn.Module):
    def __init__(self, cfg: TinyConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.pos_emb = nn.Embedding(cfg.block_size, cfg.n_embd)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = RMSNorm(cfg.n_embd)
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        self.apply(self._init_weights)
        for name, p in self.named_parameters():
            if name.endswith("proj.weight") or name.endswith("w2.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layer))

    @staticmethod
    def _init_weights(module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, past_kv=None, use_cache: bool = False):
        B, T = idx.shape
        start = 0 if past_kv is None else past_kv[0][0].shape[2]
        if start + T > self.cfg.block_size:
            raise ValueError(
                f"sequence length {start + T} exceeds block_size {self.cfg.block_size}"
            )
        pos = torch.arange(start, start + T, device=idx.device)
        x = self.tok_emb(idx) + self.pos_emb(pos)[None]
        new_past = [] if use_cache else None
        for i, block in enumerate(self.blocks):
            past = None if past_kv is None else past_kv[i]
            x, kv = block(x, past, use_cache)
            if use_cache:
                new_past.append(kv)
        logits = self.lm_head(self.ln_f(x))
        return logits, new_past

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


def kv_cache_bytes_formula(
    cfg: TinyConfig,
    batch: int,
    seq_len: int,
    dtype_bytes: int = 2,
    n_kv_head: int | None = None,
) -> int:
    """2 * batch * seq * n_layers * n_kv_heads * head_dim * dtype_bytes."""
    n_kv = cfg.n_kv_head if n_kv_head is None else n_kv_head
    return 2 * batch * seq_len * cfg.n_layer * n_kv * cfg.head_dim * dtype_bytes


@torch.no_grad()
def generate_greedy(model: TinyGPT, idx: torch.Tensor, max_new_tokens: int, use_cache: bool = True):
    """Greedy decoding from idx (B, T). Returns full tokens (B, T + max_new_tokens).

    With use_cache=True, prefill runs once and each new token costs one forward
    of length 1 with the KV cache. Without cache, the whole prefix is re-run
    every step (quadratic attention, repeated projections).
    """
    out = idx
    past = None
    if use_cache:
        logits, past = model(out, use_cache=True)
    else:
        logits, _ = model(out)
    for step in range(max_new_tokens):
        nxt = logits[:, -1].argmax(dim=-1, keepdim=True)
        out = torch.cat([out, nxt], dim=1)
        if step + 1 < max_new_tokens:
            if use_cache:
                logits, past = model(nxt, past_kv=past, use_cache=True)
            else:
                logits, _ = model(out)
    return out
