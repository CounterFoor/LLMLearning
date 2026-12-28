"""Tiny decoder-only GPT whose FFN is either dense or a top-k MoE.

Self-contained PyTorch for P3 (torch only, float32, device-agnostic: picks
mps > cuda > cpu when device="auto"). No downloads, no torch.compile.

Routing semantics follow the Month 05 scaffold (moe.py):
- router logits = x @ W_gate, softmax over all experts;
- top-k selection, gate weights renormalised over the selected k;
- Switch-style auxiliary loss E * sum_i f_i * P_i with f_i from the top-1
  expert assignment and P_i the mean router probability;
- aux-loss-free balancing: a per-expert bias is added ONLY to the score used
  for top-k selection (never to the gate weights), updated after each optimizer
  step: overloaded (count > mean) -> bias -= gamma, underloaded -> bias += gamma.

Difference from the Month 05 toy (which adds bias before the softmax): here the
bias is selection-only, matching the DeepSeek-V3 / arXiv:2408.15664 scheme.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------- #
# Config / device
# --------------------------------------------------------------------------- #
@dataclass
class MoEGPTConfig:
    vocab_size: int = 28
    n_layer: int = 2
    n_head: int = 4
    n_embd: int = 64
    block_size: int = 48
    dropout: float = 0.0
    tie_weights: bool = True
    d_ff: int = 128
    n_experts: int = 4          # <= 1 means a dense FFN layer
    top_k: int = 2
    shared_experts: int = 1
    aux_loss_coef: float = 0.0

    @property
    def is_moe(self) -> bool:
        return self.n_experts > 1

    def validate(self) -> None:
        if self.vocab_size < 2:
            raise ValueError("vocab_size must be >= 2")
        if self.n_embd % self.n_head != 0:
            raise ValueError("n_embd must be divisible by n_head")
        if self.n_layer < 1 or self.block_size < 1 or self.d_ff < 1:
            raise ValueError("n_layer, block_size and d_ff must be positive")
        if self.is_moe:
            if not (1 <= self.top_k <= self.n_experts):
                raise ValueError(
                    f"top_k must be in [1, n_experts]; got top_k={self.top_k}, n_experts={self.n_experts}"
                )
            if self.shared_experts < 0:
                raise ValueError("shared_experts must be >= 0")
        if self.aux_loss_coef < 0:
            raise ValueError("aux_loss_coef must be >= 0")


def pick_device(requested: str = "auto") -> torch.device:
    """Pick mps if available, else cuda, else cpu. Explicit names pass through."""
    if requested and requested != "auto":
        return torch.device(requested)
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


# Presets: tiny enough for a CPU smoke test and for a 48GB unified-memory Mac.
# "train" holds defaults consumed by train.py; CLI flags override them.
PRESETS = {
    "smoke": {
        "model": dict(
            n_layer=2, n_head=4, n_embd=64, block_size=48, d_ff=128,
            n_experts=4, top_k=2, shared_experts=1,
        ),
        "train": dict(
            steps=300, batch_size=16, lr=3e-3, weight_decay=0.01, grad_clip=1.0,
            eval_batches=8, log_every=50, gamma=0.01, aux_coef=0.10,
        ),
    },
    "mac": {
        "model": dict(
            n_layer=4, n_head=4, n_embd=128, block_size=96, d_ff=256,
            n_experts=8, top_k=2, shared_experts=1,
        ),
        "train": dict(
            steps=1000, batch_size=24, lr=1.5e-3, weight_decay=0.01, grad_clip=1.0,
            eval_batches=8, log_every=100, gamma=0.01, aux_coef=0.10,
        ),
    },
}


def build_config(
    preset: str,
    vocab_size: int,
    n_experts: int | None = None,
    top_k: int | None = None,
    shared_experts: int | None = None,
    aux_loss_coef: float = 0.0,
) -> MoEGPTConfig:
    """Create a MoEGPTConfig from a preset plus CLI overrides."""
    if preset not in PRESETS:
        raise ValueError(f"unknown preset {preset!r}; choose from {sorted(PRESETS)}")
    kw = dict(PRESETS[preset]["model"])
    kw["vocab_size"] = vocab_size
    kw["aux_loss_coef"] = float(aux_loss_coef)
    if n_experts is not None:
        kw["n_experts"] = int(n_experts)
    if top_k is not None:
        kw["top_k"] = int(top_k)
    if shared_experts is not None:
        kw["shared_experts"] = int(shared_experts)
    # Normalise dense mode: n_experts <= 1 means a plain dense FFN.
    if kw["n_experts"] <= 1:
        kw["n_experts"] = 0
        kw["top_k"] = 1
        kw["shared_experts"] = 0
        kw["aux_loss_coef"] = 0.0
    cfg = MoEGPTConfig(**kw)
    cfg.validate()
    return cfg


# --------------------------------------------------------------------------- #
# Routing helpers
# --------------------------------------------------------------------------- #
def route_topk(probs: torch.Tensor, bias: torch.Tensor | None, top_k: int):
    """Select top-k experts from unbiased router probabilities.

    probs : (N, E) softmax router probabilities (also the gate score source).
    bias  : optional (E,) selection-only bias (aux-loss-free). It shifts which
            experts are chosen but NOT the gate weights.
    Returns (gates (N, k), indices (N, k)). Gates are renormalised over top-k.
    """
    if top_k < 1 or top_k > probs.shape[-1]:
        raise ValueError("top_k must be in [1, number of experts]")
    selection = probs if bias is None else probs + bias
    _, indices = torch.topk(selection, k=top_k, dim=-1, largest=True, sorted=True)
    gates = torch.gather(probs, dim=-1, index=indices)
    gates = gates / gates.sum(dim=-1, keepdim=True).clamp_min(1e-9)
    return gates, indices


def aux_loss_free_bias_update(bias, counts, gamma: float):
    """Sign-rule bias update (arXiv:2408.15664); returns a new bias tensor.

    The bias is added to the router score used for selection, so an overloaded
    expert needs a *lower* bias to receive fewer tokens:
        overloaded  (count > mean): bias -= gamma
        underloaded (count < mean): bias += gamma
    No gradient flows through this update.
    """
    counts = torch.as_tensor(counts, dtype=torch.float32, device=bias.device)
    mean = counts.mean()
    new_bias = bias.detach().clone()
    new_bias[counts > mean] -= gamma
    new_bias[counts < mean] += gamma
    return new_bias


def usage_metrics(counts) -> dict:
    """Expert-utilization diagnostics from per-expert assignment counts.

    utilization_i = counts_i / sum(counts)
    entropy       = -sum_i utilization_i * log(utilization_i)   (natural log)
    norm_entropy  = entropy / log(E) in [0, 1]; 1.0 means uniform
    imbalance     = max(counts) / mean(counts); 1.0 means perfectly balanced
    """
    c = torch.as_tensor(counts, dtype=torch.float32).reshape(-1)
    n_experts = c.numel()
    total = float(c.sum().item())
    if total <= 0:
        raise ValueError("counts must sum to a positive number")
    util = c / total
    entropy = float(-(util * util.clamp_min(1e-12).log()).sum().item())
    norm_entropy = entropy / math.log(n_experts) if n_experts > 1 else 1.0
    imbalance = float(c.max().item() / (total / n_experts))
    return {
        "counts": [int(v) for v in c.tolist()],
        "utilization": [float(v) for v in util.tolist()],
        "entropy": entropy,
        "norm_entropy": float(norm_entropy),
        "imbalance": imbalance,
        "total_assignments": int(total),
        "n_experts": n_experts,
    }


# --------------------------------------------------------------------------- #
# FFN blocks
# --------------------------------------------------------------------------- #
class DenseFFN(nn.Module):
    """Two-layer GELU MLP; also used as a single expert."""

    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.w1 = nn.Linear(d_model, d_ff, bias=False)
        self.w2 = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x):
        return self.w2(F.gelu(self.w1(x)))


class MoEFFN(nn.Module):
    """Top-k routed experts + optional always-on shared experts + router gate."""

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        n_experts: int,
        top_k: int,
        shared_experts: int = 0,
        aux_loss_coef: float = 0.0,
    ):
        super().__init__()
        if n_experts < 1:
            raise ValueError("n_experts must be >= 1")
        if not (1 <= top_k <= n_experts):
            raise ValueError(f"top_k must be in [1, n_experts]; got {top_k} and {n_experts}")
        if shared_experts < 0:
            raise ValueError("shared_experts must be >= 0")
        self.d_model = d_model
        self.d_ff = d_ff
        self.n_experts = n_experts
        self.top_k = top_k
        self.shared_experts = shared_experts
        self.aux_loss_coef = float(aux_loss_coef)

        self.gate = nn.Linear(d_model, n_experts, bias=False)
        self.experts = nn.ModuleList([DenseFFN(d_model, d_ff) for _ in range(n_experts)])
        self.shared = nn.ModuleList([DenseFFN(d_model, d_ff) for _ in range(shared_experts)])
        # Selection-only bias: buffer (no gradient, moves with .to(device)).
        self.register_buffer("routing_bias", torch.zeros(n_experts))

    def forward(self, x: torch.Tensor):
        """x: (B, T, C) -> (out (B, T, C), stats dict) for one MoE layer."""
        B, T, C = x.shape
        flat = x.reshape(B * T, C)
        N = flat.shape[0]

        router_logits = self.gate(flat)                     # (N, E)
        probs = F.softmax(router_logits, dim=-1)            # unbiased gate probs
        gates, idx = route_topk(probs, self.routing_bias, self.top_k)  # (N, k), (N, k)

        # Dispatch tokens to their selected experts and combine weighted outputs.
        out = torch.zeros_like(flat)
        for e in range(self.n_experts):
            token_ids, slots = torch.where(idx == e)
            if token_ids.numel() == 0:
                continue
            expert_out = self.experts[e](flat[token_ids])   # (m, C)
            weighted = expert_out * gates[token_ids, slots].unsqueeze(-1)
            out = out.index_add(0, token_ids, weighted)
        for shared in self.shared:
            out = out + shared(flat)
        out = out.reshape(B, T, C)

        # Diagnostics stay detached; counts are computed on CPU for MPS safety.
        idx_det = idx.detach()
        counts = torch.bincount(idx_det.reshape(-1).cpu(), minlength=self.n_experts).to(torch.long)
        top1 = idx_det[:, 0]
        f_hard = torch.bincount(top1.cpu(), minlength=self.n_experts).to(torch.float32) / float(N)
        p_mean = probs.mean(dim=0)
        aux_loss = self.n_experts * (f_hard.to(p_mean.device) * p_mean).sum()
        stats = {"counts": counts, "aux_loss": aux_loss, "indices": idx_det}
        return out, stats

    @torch.no_grad()
    def update_routing_bias(self, counts, gamma: float) -> None:
        """Update selection-only bias from this step's expert assignment counts."""
        counts = torch.as_tensor(counts, dtype=torch.float32, device=self.routing_bias.device)
        mean = counts.mean()
        self.routing_bias[counts > mean] -= gamma
        self.routing_bias[counts < mean] += gamma

    @torch.no_grad()
    def reset_routing_bias(self) -> None:
        self.routing_bias.zero_()


# --------------------------------------------------------------------------- #
# Transformer
# --------------------------------------------------------------------------- #
class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: MoEGPTConfig):
        super().__init__()
        self.n_head = cfg.n_head
        self.head_dim = cfg.n_embd // cfg.n_head
        self.qkv = nn.Linear(cfg.n_embd, 3 * cfg.n_embd, bias=False)
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=False)
        self.drop = nn.Dropout(cfg.dropout)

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
        att = self.drop(att)
        y = (att @ v).transpose(1, 2).contiguous().view(B, T, C)
        return self.drop(self.proj(y))


class Block(nn.Module):
    def __init__(self, cfg: MoEGPTConfig):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.n_embd)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = nn.LayerNorm(cfg.n_embd)
        if cfg.is_moe:
            self.ffn = MoEFFN(
                cfg.n_embd, cfg.d_ff, cfg.n_experts, cfg.top_k,
                shared_experts=cfg.shared_experts, aux_loss_coef=cfg.aux_loss_coef,
            )
        else:
            self.ffn = DenseFFN(cfg.n_embd, cfg.d_ff)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        h = self.ln2(x)
        if isinstance(self.ffn, MoEFFN):
            ffn_out, stats = self.ffn(h)
            return x + ffn_out, stats
        return x + self.ffn(h), None


class TinyMoEGPT(nn.Module):
    """Decoder-only character-level GPT with dense or MoE FFNs."""

    def __init__(self, cfg: MoEGPTConfig):
        super().__init__()
        cfg.validate()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.pos_emb = nn.Embedding(cfg.block_size, cfg.n_embd)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = nn.LayerNorm(cfg.n_embd)
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        if cfg.tie_weights:
            self.lm_head.weight = self.tok_emb.weight

        self.apply(self._init_weights)
        # GPT-2-style smaller init on residual projections.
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

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None):
        """Returns (logits (B,T,V), loss scalar or None, stats dict).

        loss = CE (+ aux_loss_coef * sum-of-layers aux loss when aux is on).
        stats["counts"] is a list of per-MoE-layer CPU LongTensors.
        """
        B, T = idx.shape
        if T > self.cfg.block_size:
            raise ValueError(f"sequence length {T} exceeds block_size {self.cfg.block_size}")
        pos = torch.arange(T, device=idx.device)
        x = self.drop(self.tok_emb(idx) + self.pos_emb(pos))

        layer_stats = []
        counts_list = []
        total_aux = torch.zeros((), device=idx.device)
        n_moe = 0
        for block in self.blocks:
            x, st = block(x)
            if st is not None:
                layer_stats.append(st)
                counts_list.append(st["counts"])
                total_aux = total_aux + st["aux_loss"]
                n_moe += 1
        if n_moe > 0:
            total_aux = total_aux / float(n_moe)  # mean per MoE layer; uniform ~= 1.0

        logits = self.lm_head(self.ln_f(x))
        stats = {
            "is_moe": self.cfg.is_moe,
            "counts": counts_list,
            "layer_stats": layer_stats,
            "aux_loss": total_aux,
        }
        if counts_list:
            counts_total = sum(counts_list)
            stats["counts_total"] = counts_total
            stats["usage"] = usage_metrics(counts_total)

        loss = None
        if targets is not None:
            ce = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
            stats["ce_loss"] = ce.detach()
            loss = ce
            if self.cfg.is_moe and self.cfg.aux_loss_coef > 0:
                loss = loss + self.cfg.aux_loss_coef * total_aux
        return logits, loss, stats

    @torch.no_grad()
    def update_routing_bias(self, counts_list, gamma: float) -> None:
        """Apply the aux-loss-free sign update to every MoE layer."""
        if not self.cfg.is_moe:
            return
        moe_ffns = [b.ffn for b in self.blocks if isinstance(b.ffn, MoEFFN)]
        if len(counts_list) != len(moe_ffns):
            raise ValueError(f"expected {len(moe_ffns)} count vectors, got {len(counts_list)}")
        for ffn, counts in zip(moe_ffns, counts_list):
            ffn.update_routing_bias(counts, gamma)

    @torch.no_grad()
    def reset_routing_bias(self) -> None:
        for block in self.blocks:
            if isinstance(block.ffn, MoEFFN):
                block.ffn.reset_routing_bias()

    def routing_biases(self) -> list[list[float]]:
        out = []
        for block in self.blocks:
            if isinstance(block.ffn, MoEFFN):
                out.append([float(v) for v in block.ffn.routing_bias.detach().cpu().tolist()])
        return out


# --------------------------------------------------------------------------- #
# Parameter accounting
# --------------------------------------------------------------------------- #
def parameter_report(model: TinyMoEGPT) -> dict:
    """Count total vs active parameters.

    total  = every parameter in the model (all routed experts included).
    active = total - sum over MoE layers of (n_experts - top_k) * one_expert_params
             (embeddings + attention + norms + router + shared + top-k routed).
    Each routed expert has the same size, so "top_k selected" is well defined.
    """
    total = 0
    routed_total = 0
    routed_active = 0
    breakdown = {
        "embedding": 0,
        "attention": 0,
        "ffn_dense": 0,
        "router": 0,
        "routed_experts_total": 0,   # all routed experts in every layer
        "routed_experts_active": 0,  # top_k experts per layer
        "shared_experts": 0,
        "norm_and_other": 0,
    }
    for name, p in model.named_parameters():
        n = p.numel()
        total += n
        parts = name.split(".")
        if "ffn" in parts and "experts" in parts:
            # e.g. blocks.0.ffn.experts.3.w1.weight
            block_idx = int(parts[parts.index("blocks") + 1])
            expert_idx = int(parts[parts.index("experts") + 1])
            ffn = model.blocks[block_idx].ffn
            routed_total += n
            breakdown["routed_experts_total"] += n
            if expert_idx < ffn.top_k:
                routed_active += n
                breakdown["routed_experts_active"] += n
        elif "ffn" in parts and "shared" in parts:
            breakdown["shared_experts"] += n
        elif "ffn" in parts and "gate" in parts:
            breakdown["router"] += n
        elif "ffn" in parts:
            breakdown["ffn_dense"] += n
        elif "attn" in parts or "proj" in name:
            breakdown["attention"] += n
        elif "tok_emb" in name or "pos_emb" in name or "lm_head" in name:
            breakdown["embedding"] += n
        else:
            breakdown["norm_and_other"] += n

    inactive = routed_total - routed_active
    active = total - inactive
    return {
        "total": int(total),
        "active": int(active),
        "inactive": int(inactive),
        "active_fraction": float(active) / float(total) if total else 0.0,
        "weight_tying": bool(model.cfg.tie_weights),
        "is_moe": bool(model.cfg.is_moe),
        "breakdown": breakdown,
    }


if __name__ == "__main__":
    # Use the real tokenizer vocabulary (27 chars for the default corpus).
    from data import make_datasets

    vocab = make_datasets(seq_len=48, seed=0).info["vocab_size"]
    print(f"vocab_size={vocab} (from data.make_datasets)")
    for name in sorted(PRESETS):
        cfg = build_config(name, vocab_size=vocab)
        model = TinyMoEGPT(cfg)
        rep = parameter_report(model)
        print(
            f"{name}: total={rep['total']:,} active={rep['active']:,} "
            f"({rep['active_fraction'] * 100:.1f}%) n_experts={cfg.n_experts} top_k={cfg.top_k}"
        )
