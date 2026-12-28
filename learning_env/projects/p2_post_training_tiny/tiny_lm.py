"""Tiny causal Transformer LM shared by the SFT, DPO and GRPO stages.

The same model plays three roles:
- SFT: predict the 3 answer tokens with next-token cross-entropy.
- DPO: policy pi_theta and frozen reference pi_ref over full completions.
- GRPO: stochastic policy that samples a group of completions per prompt
  (no EOS needed: the task always has a fixed answer length of 3 tokens).

Everything is float32 and uses plain PyTorch ops only, so it runs on CPU,
CUDA and Apple Silicon MPS without device-specific code.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class TinyLMConfig:
    vocab_size: int = 13
    block_size: int = 16
    d_model: int = 48
    n_layer: int = 2
    n_head: int = 4
    d_ff: int = 128

    @property
    def head_dim(self) -> int:
        if self.d_model % self.n_head != 0:
            raise ValueError("d_model must be divisible by n_head")
        return self.d_model // self.n_head


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: TinyLMConfig):
        super().__init__()
        self.n_head = cfg.n_head
        self.head_dim = cfg.head_dim
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=-1)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=x.device), diagonal=1)
        att = att.masked_fill(mask, float("-inf"))
        att = F.softmax(att, dim=-1)
        y = att @ v
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.proj(y)


class MLP(nn.Module):
    def __init__(self, cfg: TinyLMConfig):
        super().__init__()
        self.fc1 = nn.Linear(cfg.d_model, cfg.d_ff)
        self.fc2 = nn.Linear(cfg.d_ff, cfg.d_model)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x)))


class Block(nn.Module):
    def __init__(self, cfg: TinyLMConfig):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.d_model)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = nn.LayerNorm(cfg.d_model)
        self.mlp = MLP(cfg)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class TinyLM(nn.Module):
    """Decoder-only Transformer: token + learned position embeddings, Pre-LN blocks."""

    def __init__(self, cfg: TinyLMConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos_emb = nn.Embedding(cfg.block_size, cfg.d_model)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = nn.LayerNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def forward(self, idx):
        """idx: (B, T) long tensor -> logits (B, T, vocab_size)."""
        T = idx.shape[1]
        if T > self.cfg.block_size:
            raise ValueError(f"sequence length {T} exceeds block_size {self.cfg.block_size}")
        pos = torch.arange(T, device=idx.device)
        x = self.tok_emb(idx) + self.pos_emb(pos)[None, :, :]
        for block in self.blocks:
            x = block(x)
        return self.lm_head(self.ln_f(x))

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


# --------------------------------------------------------------------------- #
# Log-prob and decoding helpers (shared by all stages)
# --------------------------------------------------------------------------- #
def completion_token_logprobs(model: TinyLM, prompt_ids, completion_ids):
    """Per-token log-prob of completion_ids given prompt_ids.

    prompt_ids: (B, P); completion_ids: (B, C) -> (B, C) log-probs.
    Only the C positions that predict completion tokens are used; prompt
    tokens never enter the loss or the DPO/GRPO log-prob.
    """
    P = prompt_ids.shape[1]
    full = torch.cat([prompt_ids, completion_ids], dim=1)
    logits = model(full[:, :-1])[:, P - 1:, :]
    logp = F.log_softmax(logits, dim=-1)
    return logp.gather(-1, completion_ids.unsqueeze(-1)).squeeze(-1)


def completion_logprobs(model: TinyLM, prompt_ids, completion_ids):
    """Summed sequence log-prob of completion_ids given prompt_ids -> (B,)."""
    return completion_token_logprobs(model, prompt_ids, completion_ids).sum(dim=-1)


def sft_loss(model: TinyLM, prompt_ids, completion_ids):
    """Mean next-token cross-entropy over completion tokens only."""
    tok = completion_token_logprobs(model, prompt_ids, completion_ids)
    return -tok.mean()


@torch.no_grad()
def greedy_generate(model: TinyLM, prompt_ids, n_tokens: int):
    """Deterministic argmax decoding for n_tokens tokens -> (B, n_tokens)."""
    was_training = model.training
    model.eval()
    seq = prompt_ids
    out = []
    for _ in range(n_tokens):
        nxt = model(seq)[:, -1, :].argmax(dim=-1, keepdim=True)
        out.append(nxt)
        seq = torch.cat([seq, nxt], dim=1)
    if was_training:
        model.train()
    return torch.cat(out, dim=1)


@torch.no_grad()
def sample_completions(model: TinyLM, prompt_ids, n_tokens: int, generator,
                       temperature: float = 1.0):
    """Sample n_tokens per prompt with the Gumbel-max trick -> (B, n_tokens).

    Random numbers are drawn on CPU from `generator` and moved to the model
    device, so sampling is device-agnostic and reproducible across CPU/MPS/CUDA.
    """
    was_training = model.training
    model.eval()
    seq = prompt_ids
    out = []
    for _ in range(n_tokens):
        logits = model(seq)[:, -1, :] / max(float(temperature), 1e-6)
        u = torch.rand(logits.shape, generator=generator).to(logits.device)
        u = u.clamp(1e-6, 1.0 - 1e-6)
        gumbel = -torch.log(-torch.log(u))
        nxt = (logits + gumbel).argmax(dim=-1, keepdim=True)
        out.append(nxt)
        seq = torch.cat([seq, nxt], dim=1)
    if was_training:
        model.train()
    return torch.cat(out, dim=1)
