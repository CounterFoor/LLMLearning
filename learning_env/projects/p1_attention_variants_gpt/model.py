"""Tiny decoder-only GPT with configurable attention for P1.

Attention knobs (all live in ModelConfig):
- n_kv_head:   MHA (== n_head), GQA (1 < n_kv_head < n_head), MQA (== 1)
- use_rope:    rotary position embedding on Q/K (split-half convention)
- qk_norm:     per-head RMSNorm on Q and K before RoPE (Qwen3 / GLM-4.5 style)
- window_size: 0 = full causal; w > 0 = sliding-window causal, each query at
               position t attends to keys in [t - w + 1, t]

Cached decoding:
- The KV cache stores pre-``repeat_kv`` K/V of shape (B, n_kv_head, T, head_dim);
  K is already RoPE-rotated. Q is never cached.
- ``forward(idx, past_kv=..., position_offset=...)`` supports single-token and
  multi-token decode. With a full cache (T_past == position_offset) the cached
  logits match a full-sequence forward to ~1e-5 in float32.

No dropout, no fused kernels, float32 default (safe on CPU / MPS / CUDA).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------- #
# Config and device helpers
# --------------------------------------------------------------------------- #
@dataclass
class ModelConfig:
    vocab_size: int = 32
    n_layer: int = 2
    n_head: int = 4
    n_kv_head: int = 2
    n_embd: int = 64
    block_size: int = 64
    use_rope: bool = True
    rope_base: float = 10000.0
    qk_norm: bool = False
    window_size: int = 0
    tie_weights: bool = True

    @property
    def head_dim(self) -> int:
        if self.n_embd % self.n_head != 0:
            raise ValueError("n_embd must be divisible by n_head")
        return self.n_embd // self.n_head

    @property
    def attn_kind(self) -> str:
        if self.n_kv_head == self.n_head:
            return "MHA"
        if self.n_kv_head == 1:
            return "MQA"
        return "GQA"

    def validate(self) -> None:
        if self.n_kv_head < 1 or self.n_kv_head > self.n_head:
            raise ValueError("need 1 <= n_kv_head <= n_head")
        if self.n_head % self.n_kv_head != 0:
            raise ValueError(
                f"n_head ({self.n_head}) must be divisible by n_kv_head ({self.n_kv_head})"
            )
        if self.head_dim % 2 != 0:
            raise ValueError("head_dim must be even (split-half RoPE)")
        if self.window_size < 0:
            raise ValueError("window_size must be >= 0")


def pick_device(preferred: str | torch.device = "auto") -> torch.device:
    """Auto device order: MPS (Apple Silicon) > CUDA > CPU."""
    if isinstance(preferred, torch.device):
        return preferred
    name = (preferred or "auto").strip().lower()
    if name != "auto":
        return torch.device(name)
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def device_label(device: torch.device) -> str:
    return str(device).replace("cuda:0", "cuda")


# --------------------------------------------------------------------------- #
# Basic ops
# --------------------------------------------------------------------------- #
class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * rms * self.weight


def precompute_rope(
    seq_len: int,
    head_dim: int,
    base: float = 10000.0,
    device=None,
    dtype: torch.dtype = torch.float32,
):
    """Return (cos, sin), each (seq_len, head_dim // 2); split-half convention."""
    if head_dim % 2 != 0:
        raise ValueError("head_dim must be even")
    half = head_dim // 2
    inv_freq = 1.0 / (base ** (torch.arange(half, device=device, dtype=torch.float32) / half))
    pos = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)  # (seq_len, half)
    return torch.cos(freqs).to(dtype), torch.sin(freqs).to(dtype)


def apply_rope(x, cos, sin):
    """Apply RoPE to the last dimension (split-half).

    x: (..., T, head_dim); cos/sin: (T, head_dim // 2).
    """
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    shape = (1,) * (x.dim() - 2) + cos.shape
    cos = cos.reshape(shape)
    sin = sin.reshape(shape)
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


def repeat_kv(x, n_rep: int):
    """(B, G, T, dk) -> (B, G * n_rep, T, dk).

    Query head h reads KV head h // n_rep (same grouping as torch.repeat_interleave
    on the head dimension).
    """
    if n_rep == 1:
        return x
    B, G, T, dk = x.shape
    return x[:, :, None].expand(B, G, n_rep, T, dk).reshape(B, G * n_rep, T, dk)


# --------------------------------------------------------------------------- #
# Attention and blocks
# --------------------------------------------------------------------------- #
class Attention(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        cfg.validate()
        self.cfg = cfg
        self.n_rep = cfg.n_head // cfg.n_kv_head
        self.head_dim = cfg.head_dim
        self.q_proj = nn.Linear(cfg.n_embd, cfg.n_head * cfg.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.n_embd, cfg.n_kv_head * cfg.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.n_embd, cfg.n_kv_head * cfg.head_dim, bias=False)
        self.o_proj = nn.Linear(cfg.n_head * cfg.head_dim, cfg.n_embd, bias=False)
        self.q_norm = RMSNorm(cfg.head_dim) if cfg.qk_norm else None
        self.k_norm = RMSNorm(cfg.head_dim) if cfg.qk_norm else None
        self._rope_cache: dict = {}

    def _rope(self, length: int, device, dtype):
        key = (length, str(device), dtype)
        if key not in self._rope_cache:
            self._rope_cache[key] = precompute_rope(
                length, self.head_dim, base=self.cfg.rope_base, device=device, dtype=dtype
            )
        return self._rope_cache[key]

    def forward(self, x, past_kv=None, position_offset: int = 0, return_kv: bool = False):
        """x: (B, T, C). Returns (out, attn) or (out, attn, (K_full, V_full)).

        past_kv is (K_past, V_past), each (B, n_kv_head, T_past, dk), covering the
        positions just before ``position_offset`` (full cache: T_past == position_offset).
        """
        B, T, C = x.shape
        H, G, dk = self.cfg.n_head, self.cfg.n_kv_head, self.head_dim
        q = self.q_proj(x).view(B, T, H, dk).transpose(1, 2)  # (B, H, T, dk)
        k = self.k_proj(x).view(B, T, G, dk).transpose(1, 2)  # (B, G, T, dk)
        v = self.v_proj(x).view(B, T, G, dk).transpose(1, 2)  # (B, G, T, dk)

        if self.q_norm is not None:
            q = self.q_norm(q)
            k = self.k_norm(k)

        if self.cfg.use_rope:
            need = position_offset + T
            cos, sin = self._rope(need, x.device, x.dtype)
            cos = cos[position_offset:need]
            sin = sin[position_offset:need]
            q = apply_rope(q, cos, sin)
            k = apply_rope(k, cos, sin)

        # Cache stores pre-repeat K/V; K already has RoPE applied.
        if past_kv is not None:
            k_past, v_past = past_kv
            if k_past.shape != (B, G, k_past.shape[2], dk) or v_past.shape != k_past.shape:
                raise ValueError(
                    f"past_kv shape {tuple(k_past.shape)} incompatible with "
                    f"batch={B}, n_kv_head={G}, head_dim={dk}"
                )
            k = torch.cat([k_past, k], dim=2)
            v = torch.cat([v_past, v], dim=2)

        kv = (k, v) if return_kv else None
        T_total = k.shape[2]
        key_start = position_offset - (T_total - T)
        if key_start < 0:
            raise ValueError("cache covers fewer tokens than position_offset implies")

        # allowed[b, h, i, j]: query at absolute position q_pos may read key k_pos.
        q_pos = torch.arange(position_offset, position_offset + T, device=x.device, dtype=torch.float32)[:, None]
        k_pos = torch.arange(key_start, key_start + T_total, device=x.device, dtype=torch.float32)[None, :]
        allowed = k_pos <= q_pos
        if self.cfg.window_size > 0:
            allowed = allowed & (k_pos >= q_pos - self.cfg.window_size + 1)

        k_rep = repeat_kv(k, self.n_rep)
        v_rep = repeat_kv(v, self.n_rep)
        scores = (q @ k_rep.transpose(-2, -1)) / math.sqrt(dk)
        scores = scores.masked_fill(~allowed, float("-inf"))
        attn = torch.softmax(scores, dim=-1)
        y = (attn @ v_rep).transpose(1, 2).contiguous().view(B, T, C)
        out = self.o_proj(y)
        if return_kv:
            return out, attn, kv
        return out, attn


class MLP(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        hidden = int(8 * cfg.n_embd / 3)
        hidden = (hidden + 7) // 8 * 8
        self.w1 = nn.Linear(cfg.n_embd, hidden, bias=False)
        self.w3 = nn.Linear(cfg.n_embd, hidden, bias=False)
        self.w2 = nn.Linear(hidden, cfg.n_embd, bias=False)

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.ln1 = RMSNorm(cfg.n_embd)
        self.attn = Attention(cfg)
        self.ln2 = RMSNorm(cfg.n_embd)
        self.mlp = MLP(cfg)

    def forward(self, x, past_kv=None, position_offset: int = 0, return_kv: bool = False):
        if return_kv:
            a, _, kv = self.attn(
                self.ln1(x), past_kv=past_kv, position_offset=position_offset, return_kv=True
            )
        else:
            a, _ = self.attn(self.ln1(x), past_kv=past_kv, position_offset=position_offset)
            kv = None
        x = x + a
        x = x + self.mlp(self.ln2(x))
        return (x, kv) if return_kv else x


# --------------------------------------------------------------------------- #
# GPT model
# --------------------------------------------------------------------------- #
class GPT(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        cfg.validate()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = RMSNorm(cfg.n_embd)
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        if cfg.tie_weights:
            self.lm_head.weight = self.tok_emb.weight
        self.apply(self._init_weights)
        # Scale residual output projections (GPT-2 style).
        for name, p in self.named_parameters():
            if name.endswith("o_proj.weight") or name.endswith("w2.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layer))

    @staticmethod
    def _init_weights(module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self,
        idx,
        targets=None,
        past_kv=None,
        position_offset: int = 0,
        return_kv: bool = False,
    ):
        """Return (logits, loss) or (logits, loss, new_kv) when return_kv=True.

        idx: (B, T) token ids. new_kv: tuple over layers of (K_full, V_full),
        each (B, n_kv_head, T_past + T, head_dim), K already RoPE-rotated.
        """
        B, T = idx.shape
        if position_offset + T > self.cfg.block_size:
            raise ValueError(
                f"positions {position_offset}..{position_offset + T - 1} exceed "
                f"block_size {self.cfg.block_size}"
            )
        if past_kv is not None:
            T_past = past_kv[0][0].shape[2]
            if T_past != position_offset:
                raise ValueError(
                    f"full cache expected: past_kv has {T_past} tokens but "
                    f"position_offset={position_offset}"
                )
        x = self.tok_emb(idx)
        new_kv = [] if return_kv else None
        for i, block in enumerate(self.blocks):
            layer_past = None if past_kv is None else past_kv[i]
            if return_kv:
                x, kv = block(
                    x, past_kv=layer_past, position_offset=position_offset, return_kv=True
                )
                new_kv.append(kv)
            else:
                x = block(x, past_kv=layer_past, position_offset=position_offset)
        logits = self.lm_head(self.ln_f(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
        if return_kv:
            return logits, loss, tuple(new_kv)
        return logits, loss

    def num_params(self, non_embedding: bool = False) -> int:
        n = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n -= self.tok_emb.weight.numel()
        return n

    @torch.no_grad()
    def generate(
        self,
        idx,
        max_new_tokens: int,
        use_cache: bool = True,
        temperature: float = 0.0,
        top_k: int | None = None,
    ):
        """Autoregressive sampling. temperature <= 0 means greedy decoding."""
        was_training = self.training
        self.eval()
        T = idx.shape[1]
        if T + max_new_tokens > self.cfg.block_size:
            raise ValueError(
                f"generation length {T + max_new_tokens} exceeds block_size {self.cfg.block_size}"
            )
        out = idx

        def pick(logits):
            if temperature <= 0.0:
                return logits.argmax(dim=-1, keepdim=True)
            logits = logits / temperature
            if top_k is not None:
                k = min(top_k, logits.size(-1))
                v, _ = torch.topk(logits, k)
                logits = logits.masked_fill(logits < v[:, [-1]], float("-inf"))
            probs = torch.softmax(logits, dim=-1)
            return torch.multinomial(probs, num_samples=1)

        if not use_cache:
            for _ in range(max_new_tokens):
                logits, _ = self.forward(out)
                out = torch.cat([out, pick(logits[:, -1, :])], dim=1)
            if was_training:
                self.train()
            return out

        logits, _, kv = self.forward(out, return_kv=True)
        pos = T
        for step in range(max_new_tokens):
            nxt = pick(logits[:, -1, :])
            out = torch.cat([out, nxt], dim=1)
            if step + 1 < max_new_tokens:
                logits, _, kv = self.forward(
                    nxt, past_kv=kv, position_offset=pos, return_kv=True
                )
                pos += 1
        if was_training:
            self.train()
        return out


# --------------------------------------------------------------------------- #
# Cache equivalence helper
# --------------------------------------------------------------------------- #
@torch.no_grad()
def cached_decode_logits(model: GPT, idx, prefill_len: int = 8, chunk: int = 1):
    """Prefill ``prefill_len`` tokens, then decode the rest with cache.

    chunk=1 is token-by-token decode; chunk>1 feeds several tokens per call.
    Returns logits of shape (B, T, vocab) aligned with a full-sequence forward.
    """
    was_training = model.training
    model.eval()
    T = idx.shape[1]
    if prefill_len < 1 or prefill_len > T:
        raise ValueError("prefill_len must be in [1, T]")
    out, _, kv = model(idx[:, :prefill_len], return_kv=True)
    pieces = [out]
    pos = prefill_len
    while pos < T:
        end = min(T, pos + chunk)
        out, _, kv = model(idx[:, pos:end], past_kv=kv, position_offset=pos, return_kv=True)
        pieces.append(out)
        pos = end
    if was_training:
        model.train()
    return torch.cat(pieces, dim=1)
