"""A minimal, readable character-level GPT for the P0 nanoGPT bridge.

Decoder-only Transformer with:
- learned token + positional embeddings (wte, wpe),
- Pre-LN blocks (LayerNorm before attention / MLP),
- causal multi-head self-attention written with plain matmuls (Month 02 shapes),
- GELU MLP (4x expansion),
- weight tying between token embedding and LM head.

No FlashAttention, no fused kernels, no torch.compile: the point is that every
shape in Month 02/03 can be traced by hand. Runs on CPU, CUDA, or Apple MPS
(float32 only; no float64 and no CUDA-only calls).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GPTConfig:
    vocab_size: int = 29
    block_size: int = 64
    n_layer: int = 3
    n_head: int = 4
    n_embd: int = 96
    dropout: float = 0.0
    bias: bool = False
    tie_weights: bool = True

    @property
    def head_dim(self) -> int:
        if self.n_embd % self.n_head != 0:
            raise ValueError("n_embd must be divisible by n_head")
        return self.n_embd // self.n_head


def pick_device(requested: str = "auto") -> torch.device:
    """Resolve --device: auto picks mps > cuda > cpu; explicit names are checked."""
    req = (requested or "auto").strip().lower()
    mps_ok = bool(hasattr(torch.backends, "mps") and torch.backends.mps.is_available())
    cuda_ok = bool(torch.cuda.is_available())
    if req == "auto":
        if mps_ok:
            return torch.device("mps")
        if cuda_ok:
            return torch.device("cuda")
        return torch.device("cpu")
    if req == "mps":
        if not mps_ok:
            raise RuntimeError("device 'mps' requested but Apple MPS is not available")
        return torch.device("mps")
    if req == "cuda":
        if not cuda_ok:
            raise RuntimeError("device 'cuda' requested but CUDA is not available")
        return torch.device("cuda")
    if req == "cpu":
        return torch.device("cpu")
    raise ValueError(f"unknown device {requested!r}; choose auto, mps, cuda, or cpu")


class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention, plain matmul version (Month 02 shapes).

    Shapes:
        x:    (B, T, C)
        q,k,v:(B, H, T, hd)  after split -> view(B,T,H,hd) -> transpose(1,2)
        att:  (B, H, T, T)   softmax(q @ k^T / sqrt(hd) + causal mask)
        y:    (B, T, C)      att @ v -> transpose(1,2) -> view(B,T,C) -> c_proj
    """

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        if cfg.n_embd % cfg.n_head != 0:
            raise ValueError("n_embd must be divisible by n_head")
        self.n_head = cfg.n_head
        self.n_embd = cfg.n_embd
        self.head_dim = cfg.head_dim
        self.c_attn = nn.Linear(cfg.n_embd, 3 * cfg.n_embd, bias=cfg.bias)
        self.c_proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=cfg.bias)
        self.attn_dropout = nn.Dropout(cfg.dropout)
        self.resid_dropout = nn.Dropout(cfg.dropout)
        # True marks positions that must be masked out (strictly upper triangle).
        # Built on CPU and moved with the model, so no triu() call happens on MPS.
        mask = torch.triu(
            torch.ones(cfg.block_size, cfg.block_size, dtype=torch.bool), diagonal=1
        )
        self.register_buffer("causal_mask", mask, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        if T > self.causal_mask.size(0):
            raise ValueError(
                f"sequence length {T} exceeds block_size {self.causal_mask.size(0)}"
            )
        q, k, v = self.c_attn(x).split(C, dim=-1)  # each (B, T, C)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)  # (B, H, T, hd)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(self.head_dim))  # (B, H, T, T)
        att = att.masked_fill(self.causal_mask[:T, :T], float("-inf"))
        att = F.softmax(att, dim=-1)
        att = self.attn_dropout(att)
        y = att @ v  # (B, H, T, hd)
        y = y.transpose(1, 2).contiguous().view(B, T, C)  # (B, T, C)
        y = self.resid_dropout(self.c_proj(y))
        return y


class MLP(nn.Module):
    """Position-wise feed-forward network: C -> 4C -> C with GELU (GPT-2 style)."""

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.c_fc = nn.Linear(cfg.n_embd, 4 * cfg.n_embd, bias=cfg.bias)
        self.c_proj = nn.Linear(4 * cfg.n_embd, cfg.n_embd, bias=cfg.bias)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.c_proj(F.gelu(self.c_fc(x))))


class Block(nn.Module):
    """Pre-LN Transformer block: x + attn(ln_1(x)); x + mlp(ln_2(x))."""

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.ln_1 = nn.LayerNorm(cfg.n_embd)
        self.attn = CausalSelfAttention(cfg)
        self.ln_2 = nn.LayerNorm(cfg.n_embd)
        self.mlp = MLP(cfg)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x


class GPT(nn.Module):
    """Decoder-only character-level GPT. forward(idx, targets=None) -> (logits, loss)."""

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg
        self.wte = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.wpe = nn.Embedding(cfg.block_size, cfg.n_embd)
        self.drop = nn.Dropout(cfg.dropout)
        self.h = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = nn.LayerNorm(cfg.n_embd)
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)

        self.apply(self._init_weights)
        # GPT-2 style scaling for residual output projections (stabler deep init).
        for name, p in self.named_parameters():
            if name.endswith("c_proj.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layer))
        if cfg.tie_weights:
            self.lm_head.weight = self.wte.weight

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None):
        """idx: (B, T) long; targets: (B, T) long or None.

        Returns logits (B, T, vocab_size) and, when targets is given, the mean
        next-token cross-entropy loss (scalar).
        """
        B, T = idx.shape
        if T > self.cfg.block_size:
            raise ValueError(f"sequence length {T} exceeds block_size {self.cfg.block_size}")
        pos = torch.arange(0, T, dtype=torch.long, device=idx.device)
        x = self.drop(self.wte(idx) + self.wpe(pos))  # (B, T, n_embd)
        for block in self.h:
            x = block(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)  # (B, T, vocab_size)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: int | None = None,
    ) -> torch.Tensor:
        """Autoregressive sampling (no KV cache: re-runs the cropped prefix each step).

        idx: (B, T) long tensor. Returns (B, T + max_new_tokens).
        temperature <= 0 means greedy decoding; top_k=None disables top-k filtering.
        """
        was_training = self.training
        self.eval()
        try:
            for _ in range(max_new_tokens):
                idx_cond = idx[:, -self.cfg.block_size:]
                logits, _ = self(idx_cond)
                last = logits[:, -1, :]  # (B, vocab_size)
                if temperature is None or temperature <= 0:
                    idx_next = torch.argmax(last, dim=-1, keepdim=True)
                else:
                    last = last / float(temperature)
                    if top_k is not None and top_k > 0:
                        k = min(int(top_k), last.size(-1))
                        kth = torch.topk(last, k, dim=-1).values[:, -1:]
                        last = last.masked_fill(last < kth, float("-inf"))
                    probs = F.softmax(last, dim=-1)
                    idx_next = torch.multinomial(probs, num_samples=1)
                idx = torch.cat((idx, idx_next), dim=1)
            return idx
        finally:
            if was_training:
                self.train()

    def num_params(self, non_embedding: bool = False) -> int:
        """Total parameter count; non_embedding also excludes wte and wpe."""
        n = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n -= self.wte.weight.numel() + self.wpe.weight.numel()
        return n
