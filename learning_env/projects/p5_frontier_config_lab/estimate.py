"""P5 estimate lab: params, active params, KV cache, FLOPs, MoE load.

Pure Python/stdlib; no downloads, no torch. Every derived number is labelled:
    (no marker)  computed from SOURCES-verified fields only ("S")
    *            computed with at least one teaching-approximation field
                 (approx_fields in configs.py; "教学近似", "S+A")

CLI:
    python estimate.py                 # full report: hits + tables + notes
    python estimate.py --table         # config reference table (--table or default)
    python estimate.py --hits          # official-number hit table only
    python estimate.py --seq 8192      # reference sequence length for attention FLOPs/token
    python estimate.py --dtype-bytes 1 # FP8 KV cache accounting
"""
from __future__ import annotations

import argparse

from configs import ANCHORS, CONFIGS, get_config, validate_configs

PARAM_TOL = 0.05          # relative tolerance for param-count hits
CACHE_ELEM_TOL = 1e-6     # exact match expected for cache element counts
ANCHOR_TOL = 0.01         # relative tolerance for repo anchors
REF_SEQ_LEN = 4096        # reference seq length for attention FLOPs/token
DEFAULT_DTYPE_BYTES = 2   # fp16 / bf16 KV cache
EMPTY = "—"


# --------------------------------------------------------------------------- #
# Field helpers
# --------------------------------------------------------------------------- #
def merged_fields(entry: dict) -> tuple[dict, set[str], set[str]]:
    """Return (merged fields, approx keys, sourced keys).

    approx_fields take part in teaching arithmetic but never count as verified.
    """
    approx = set(entry.get("approx_fields", {}).keys())
    sourced = set(entry.get("fields", {}).keys())
    merged = dict(entry.get("fields", {}))
    merged.update(entry.get("approx_fields", {}))
    return merged, approx, sourced


def is_moe(entry: dict) -> bool:
    return "n_experts" in entry["fields"] or "n_experts" in entry["approx_fields"]


# --------------------------------------------------------------------------- #
# Formula core
# --------------------------------------------------------------------------- #
def training_flops(n_params: float, tokens: float) -> float:
    """6ND: forward 2ND + backward 4ND (Kaplan / month_06 convention)."""
    return 6.0 * n_params * tokens


def attention_train_flops_per_token(n_layers: int, d_model: int, seq_len: int) -> float:
    """Attention term per token for training: 12 * L * d * S (month_06 formula).

    The 6N term already covers Q/K/V/O projections; this is the extra S^2 term
    from QK^T and AV (forward + backward). For dense full attention only.
    """
    return 12.0 * n_layers * d_model * seq_len


def kv_cache_bytes_per_token(
    n_layers: int,
    *,
    n_kv_heads: int | None = None,
    head_dim: int | None = None,
    mla_latent_dim: int | None = None,
    mla_rope_dim: int = 0,
    dtype_bytes: int = 2,
) -> int:
    """KV cache bytes per token across all layers.

    GQA/MHA/MQA: 2 * n_kv_heads * head_dim elements per layer per token.
    MLA        : mla_latent_dim + mla_rope_dim elements per layer per token
                 (DeepSeek-V2: 512 + 64 = 576 elements, not 2 * H * d_head).
    """
    if dtype_bytes <= 0:
        raise ValueError("dtype_bytes must be positive")
    if mla_latent_dim is not None:
        per_layer = mla_latent_dim + mla_rope_dim
    else:
        if n_kv_heads is None or head_dim is None:
            raise ValueError("need mla_latent_dim or (n_kv_heads, head_dim)")
        per_layer = 2 * n_kv_heads * head_dim
    return int(per_layer * n_layers * dtype_bytes)


def kv_cache_elements_per_layer(entry: dict):
    """Return (kind, elements, approx_used) for one token in one layer, or None."""
    merged, approx, _ = merged_fields(entry)
    if "mla_latent_dim" in merged and "mla_rope_dim" in merged:
        used = {"mla_latent_dim", "mla_rope_dim"} & approx
        return "mla", int(merged["mla_latent_dim"] + merged["mla_rope_dim"]), bool(used)
    if "n_kv_heads" in merged and "head_dim" in merged:
        nkv = int(merged["n_kv_heads"])
        nh = merged.get("n_heads")
        if nh is not None and int(nh) == nkv:
            kind = "mha"
        elif nkv == 1:
            kind = "mqa"
        else:
            kind = "gqa"
        used = {"n_kv_heads", "head_dim"} & approx
        return kind, 2 * nkv * int(merged["head_dim"]), bool(used)
    return None


def kv_cache_stats(entry: dict, dtype_bytes: int = DEFAULT_DTYPE_BYTES):
    """Derived KV cache stats for one config entry, or None if fields are missing."""
    el = kv_cache_elements_per_layer(entry)
    if el is None:
        return None
    kind, per_layer, uses_approx = el
    merged, approx, _ = merged_fields(entry)
    bytes_per_token = None
    n_layers = merged.get("n_layers")
    if n_layers is not None:
        bytes_per_token = per_layer * int(n_layers) * dtype_bytes
        uses_approx = uses_approx or ("n_layers" in approx)
    return {
        "kind": kind,
        "per_layer_elements": per_layer,
        "n_layers": n_layers,
        "bytes_per_token": bytes_per_token,
        "kib_per_token": (bytes_per_token / 1024.0) if bytes_per_token is not None else None,
        "uses_approx": uses_approx,
    }


def derive_params(entry: dict):
    """Derive total/active params from architecture fields (teaching formula).

    Requires n_layers, d_model, n_heads, n_kv_heads, head_dim, ffn_hidden,
    vocab_size (plus optional n_experts/top_k/n_shared_experts/tie_weights).
    MLA parameter formulas (low-rank q/kv projections) are out of scope here,
    so MLA entries are skipped. Returns None when fields are insufficient.

    Per layer:
        attn = d*(H*d_head) + 2*d*(H_kv*d_head) + (H*d_head)*d      (SwiGLU-era, no bias)
        dense mlp = 3 * d * ffn_hidden                               (w1, w3, w2)
        MoE mlp   = (n_experts + shared) * 3 * d * ffn_hidden        (total)
                  = (top_k + shared)     * 3 * d * ffn_hidden        (active)
        embed block = vocab * d  (tied)  or  2 * vocab * d  (untied)
    """
    merged, approx, _ = merged_fields(entry)
    needed = ("n_layers", "d_model", "n_heads", "n_kv_heads", "head_dim", "ffn_hidden", "vocab_size")
    if not all(k in merged for k in needed):
        return None
    if "mla_latent_dim" in merged:
        return None
    n_layers = int(merged["n_layers"])
    d = int(merged["d_model"])
    nh = int(merged["n_heads"])
    nkv = int(merged["n_kv_heads"])
    hd = int(merged["head_dim"])
    ff = int(merged["ffn_hidden"])
    vocab = int(merged["vocab_size"])
    tie = bool(merged.get("tie_weights", True))

    attn = d * (nh * hd) + 2 * d * (nkv * hd) + (nh * hd) * d
    n_exp = int(merged.get("n_experts") or 0)
    shared = int(merged.get("n_shared_experts") or 0)
    top_k = int(merged.get("top_k") or 0)
    if n_exp > 0:
        per_expert = 3 * d * ff
        mlp_total = (n_exp + shared) * per_expert
        mlp_active = (top_k + shared) * per_expert
        moe = True
    else:
        mlp_total = mlp_active = 3 * d * ff
        moe = False

    embed_block = vocab * d * (1 if tie else 2)
    total = embed_block + n_layers * (attn + mlp_total)
    active = embed_block + n_layers * (attn + mlp_active)
    approx_used = bool((set(needed) | {"tie_weights", "n_experts", "top_k", "n_shared_experts"}) & approx)
    return {
        "total_params": total,
        "active_params": active,
        "total_b": total / 1e9,
        "active_b": active / 1e9,
        "moe": moe,
        "uses_approx": approx_used,
        "breakdown": {
            "embed_and_head": embed_block,
            "attn_per_layer": attn,
            "mlp_total_per_layer": mlp_total,
            "mlp_active_per_layer": mlp_active,
        },
    }


def moe_stats(entry: dict, dtype_bytes: int = DEFAULT_DTYPE_BYTES):
    """MoE expert-touch fraction and all-to-all lower bound, or None if not MoE."""
    fields = entry["fields"]
    if "n_experts" not in fields and "top_k" not in fields:
        return None
    merged, approx, _ = merged_fields(entry)
    n_exp = fields.get("n_experts")
    top_k = fields.get("top_k")
    shared = fields.get("n_shared_experts", 0) or 0
    touch = None
    if n_exp and top_k:
        touch = (top_k + shared) / n_exp
    a2a_bytes = None
    if top_k and "d_model" in merged:
        # dispatch + combine for one MoE layer: 2 * top_k * d_model * dtype_bytes
        a2a_bytes = 2 * int(top_k) * int(merged["d_model"]) * dtype_bytes
    return {
        "n_experts": n_exp,
        "top_k": top_k,
        "n_shared": shared,
        "expert_touch_fraction": touch,
        "all2all_bytes_per_token_per_layer": a2a_bytes,
        "all2all_uses_approx": "d_model" in approx,
    }


# --------------------------------------------------------------------------- #
# Official-number hit counter (positive feedback)
# --------------------------------------------------------------------------- #
def _make_hit(model: str, metric: str, computed: float, reported: float,
              unit: str, tolerance: float, uses_approx: bool) -> dict:
    rel_err = abs(computed - reported) / abs(reported) if reported != 0 else float("inf")
    return {
        "model": model,
        "metric": metric,
        "computed": computed,
        "reported": reported,
        "unit": unit,
        "rel_err": rel_err,
        "tolerance": tolerance,
        "ok": rel_err <= tolerance,
        "uses_approx": uses_approx,
    }


def compute_hits(configs=None, anchors=None, dtype_bytes: int = DEFAULT_DTYPE_BYTES):
    """Compare derived estimates with official numbers stored in configs.py.

    Returns (hits, n_hit, n_total).
    """
    configs = CONFIGS if configs is None else configs
    anchors = ANCHORS if anchors is None else anchors
    hits: list[dict] = []
    for entry in configs:
        fields = entry["fields"]
        derived = derive_params(entry)
        if derived is not None and "total_params_b" in fields:
            hits.append(_make_hit(
                entry["name"], "total_params", derived["total_b"],
                float(fields["total_params_b"]), "B", PARAM_TOL, derived["uses_approx"],
            ))
        if derived is not None and is_moe(entry) and "active_params_b" in fields:
            hits.append(_make_hit(
                entry["name"], "active_params", derived["active_b"],
                float(fields["active_params_b"]), "B", PARAM_TOL, derived["uses_approx"],
            ))
        if "mla_cache_elements" in fields:
            el = kv_cache_elements_per_layer(entry)
            if el is not None:
                hits.append(_make_hit(
                    entry["name"], "mla_cache_elements/token/layer", float(el[1]),
                    float(fields["mla_cache_elements"]), "elem", CACHE_ELEM_TOL, el[2],
                ))
    for anchor in anchors:
        entry = get_config(anchor["model"])
        stats = kv_cache_stats(entry, dtype_bytes=anchor.get("dtype_bytes", dtype_bytes))
        if stats is None or stats["kib_per_token"] is None:
            continue
        hits.append(_make_hit(
            anchor["model"], anchor["metric"], stats["kib_per_token"],
            float(anchor["value"]), "KiB", ANCHOR_TOL, stats["uses_approx"],
        ))
    n_hit = sum(1 for h in hits if h["ok"])
    return hits, n_hit, len(hits)


def format_hits(hits, n_hit: int, n_total: int) -> str:
    lines = [f"一、官方数字命中 {n_hit}/{n_total}  [徽章: 官方数字命中 {n_hit}/{n_total}]"]
    if n_total == 0:
        lines.append("  (no checks)")
        return "\n".join(lines)
    for h in hits:
        tag = ("[HIT]" if h["ok"] else "[MISS]").ljust(7)
        src = "教学近似字段" if h["uses_approx"] else "sourced"
        tol = f"{h['tolerance'] * 100:.4g}%"
        lines.append(
            f"  {tag} {h['model']:<18s} {h['metric']:<32s} "
            f"{h['computed']:>10.2f} {h['unit']:<4s} vs {h['reported']:>10.2f} {h['unit']:<4s} "
            f"err {h['rel_err'] * 100:6.3f}%  tol {tol:<7s} ({src})"
        )
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Table builders / formatters
# --------------------------------------------------------------------------- #
def fmt_context(fields: dict) -> str:
    native = fields.get("context_native")
    extended = fields.get("context_extended")
    infer = fields.get("context_infer")
    if native is not None and extended is not None:
        return f"{native:,}→{extended:,}"
    if native is not None and infer is not None:
        return f"{native:,}→{infer:,}"
    if native is not None:
        return f"{native:,}"
    if extended is not None:
        return f"{extended:,}"
    return EMPTY


def _special_features(entry: dict) -> str:
    f, _, _ = merged_fields(entry)
    parts: list[str] = []
    if isinstance(f.get("attention"), str):
        parts.append(f["attention"])
    if "kv_reduction_vs_67b_pct" in f:
        parts.append(f"KV -{f['kv_reduction_vs_67b_pct']}% vs DeepSeek 67B")
    if "n_layers" in entry.get("fields", {}):
        parts.append(f"{f['n_layers']} layers")
    if "hybrid" in f:
        parts.append(str(f["hybrid"]))
    if f.get("irope"):
        parts.append(
            f"iRoPE {f.get('irope_rope_per_cycle', '?')} RoPE(chunk {f.get('irope_chunk', '?')})"
            f" + {f.get('irope_nope_per_cycle', '?')} NoPE"
        )
    if "dsa_topk" in f:
        parts.append(f"DSA top-k={f['dsa_topk']}")
    if f.get("qk_norm"):
        parts.append("QK-Norm")
    if f.get("sliding_full_alternating"):
        parts.append("sliding/full alternating")
    if f.get("attention_sinks"):
        parts.append("attention sinks")
    if f.get("mhc"):
        parts.append("mHC")
    if f.get("yarn"):
        parts.append(f"YaRN x{f['yarn_factor']}" if "yarn_factor" in f else "YaRN")
    if f.get("dual_chunk_attention"):
        parts.append("Dual Chunk Attention")
    if f.get("loss_free_balancing"):
        parts.append("loss-free balancing")
    if f.get("mtp"):
        parts.append(f"MTP({f['mtp_layers']})" if "mtp_layers" in f else "MTP")
    if f.get("fp8"):
        parts.append("FP8")
    if f.get("aux_loss"):
        parts.append("aux loss")
    if f.get("router_z_loss"):
        parts.append("router z-loss")
    if "train_tokens_t" in f:
        parts.append(f"train {f['train_tokens_t']}T tokens")
    return " | ".join(parts) if parts else EMPTY


def build_param_rows(configs=None) -> list[dict]:
    configs = CONFIGS if configs is None else configs
    rows = []
    for entry in configs:
        fields = entry["fields"]
        total_b = fields.get("total_params_b")
        active_b = fields.get("active_params_b")
        moe = is_moe(entry)
        if active_b is None and total_b is not None and not moe:
            active_b = total_b  # dense: active params = total params
        act_pct = None
        if total_b and active_b is not None and total_b > 0:
            act_pct = 100.0 * active_b / total_b
        n_exp = fields.get("n_experts")
        top_k = fields.get("top_k")
        shared = fields.get("n_shared_experts", 0) or 0
        if n_exp:
            moe_str = f"{n_exp}/{top_k}/+{shared}"
            touch = (top_k + shared) / n_exp * 100.0
        elif top_k:
            moe_str = f"?/{top_k}/+{shared}"
            touch = None
        else:
            moe_str = EMPTY
            touch = None
        rows.append({
            "name": entry["name"],
            "total_b": total_b,
            "active_b": active_b,
            "act_pct": act_pct,
            "moe_str": moe_str,
            "expert_touch_pct": touch,
            "context": fmt_context(fields),
            "confidence": entry["confidence"],
        })
    return rows


def build_compute_rows(configs=None, seq_len: int = REF_SEQ_LEN,
                       dtype_bytes: int = DEFAULT_DTYPE_BYTES) -> list[dict]:
    configs = CONFIGS if configs is None else configs
    rows = []
    for entry in configs:
        merged, approx, _ = merged_fields(entry)
        fields = entry["fields"]
        stats = kv_cache_stats(entry, dtype_bytes=dtype_bytes)
        attn_gf = None
        attn_approx = False
        if "n_layers" in merged and "d_model" in merged:
            attn_gf = attention_train_flops_per_token(
                int(merged["n_layers"]), int(merged["d_model"]), seq_len) / 1e9
            attn_approx = bool({"n_layers", "d_model"} & approx)
        active_b = fields.get("active_params_b")
        if active_b is None and fields.get("total_params_b") is not None and not is_moe(entry):
            active_b = fields.get("total_params_b")
        six_n_gf = 6.0 * active_b if active_b is not None else None
        attn_share = None
        if attn_gf is not None and six_n_gf is not None:
            attn_share = 100.0 * attn_gf / (six_n_gf + attn_gf)
        rows.append({
            "name": entry["name"],
            "attn_kind": stats["kind"] if stats else EMPTY,
            "kv_elem_per_layer": stats["per_layer_elements"] if stats else None,
            "kv_kib": stats["kib_per_token"] if stats else None,
            "kv_approx": bool(stats and stats["uses_approx"]),
            "attn_gf": attn_gf,
            "attn_approx": attn_approx,
            "six_n_gf": six_n_gf,
            "attn_share": attn_share,
            "uses_approx": bool((stats and stats["uses_approx"]) or attn_approx),
        })
    return rows


def build_moe_rows(configs=None, dtype_bytes: int = DEFAULT_DTYPE_BYTES) -> list[dict]:
    configs = CONFIGS if configs is None else configs
    rows = []
    for entry in configs:
        ms = moe_stats(entry, dtype_bytes=dtype_bytes)
        if ms is None:
            continue
        a2a_kib = (ms["all2all_bytes_per_token_per_layer"] / 1024.0
                   if ms["all2all_bytes_per_token_per_layer"] is not None else None)
        rows.append({
            "name": entry["name"],
            "n_experts": ms["n_experts"],
            "top_k": ms["top_k"],
            "n_shared": ms["n_shared"],
            "expert_touch_pct": (ms["expert_touch_fraction"] * 100.0
                                 if ms["expert_touch_fraction"] is not None else None),
            "all2all_kib": a2a_kib,
            "all2all_approx": ms["all2all_uses_approx"],
        })
    return rows


def format_param_table(rows: list[dict]) -> str:
    header = (
        f"{'model':<20s} {'total_B':>8s} {'active_B':>8s} {'act%':>6s}  "
        f"{'MoE(routed/top-k/+sh)':<22s} {'expert_touch%':>13s}  {'context':<22s} conf"
    )
    lines = ["二、参数与稀疏（官方报告值；dense 模型 active = total）", header, "-" * len(header)]
    for r in rows:
        total = f"{r['total_b']:.2f}" if r["total_b"] is not None else EMPTY
        active = f"{r['active_b']:.2f}" if r["active_b"] is not None else EMPTY
        act_pct = f"{r['act_pct']:.1f}%" if r["act_pct"] is not None else EMPTY
        touch = f"{r['expert_touch_pct']:.2f}%" if r["expert_touch_pct"] is not None else EMPTY
        lines.append(
            f"{r['name']:<20s} {total:>8s} {active:>8s} {act_pct:>6s}  "
            f"{r['moe_str']:<22s} {touch:>13s}  {r['context']:<22s} {r['confidence']}"
        )
    return "\n".join(lines)


def format_compute_table(rows: list[dict], seq_len: int, dtype_bytes: int) -> str:
    seq_tag = f"{seq_len // 1024}K" if seq_len % 1024 == 0 and seq_len >= 1024 else str(seq_len)
    header = (
        f"{'model':<20s} {'kind':<5s} {'KV elem/layer':>13s} {'KV KiB/tok':>11s}  "
        f"{'attn GF/tok@' + seq_tag:>15s} {'6N GF/tok':>10s} {'attn@' + seq_tag + '%':>9s}  src"
    )
    lines = [
        f"三、显存与计算估算（KV @ {dtype_bytes} B/elem；* = 含教学近似字段）",
        header,
        "-" * len(header),
    ]
    for r in rows:
        elem = f"{r['kv_elem_per_layer']}" if r["kv_elem_per_layer"] is not None else EMPTY
        if r["kv_kib"] is not None:
            kv = f"{r['kv_kib']:.2f}{'*' if r['kv_approx'] else ''}"
        else:
            kv = EMPTY
        if r["attn_gf"] is not None:
            attn = f"{r['attn_gf']:.2f}{'*' if r['attn_approx'] else ''}"
        else:
            attn = EMPTY
        six_n = f"{r['six_n_gf']:.2f}" if r["six_n_gf"] is not None else EMPTY
        if r["attn_share"] is not None:
            share = f"{r['attn_share']:.1f}%{'*' if r['attn_approx'] else ''}"
        else:
            share = EMPTY
        if r["uses_approx"]:
            src = "S+A"
        elif r["kv_kib"] is not None or r["attn_gf"] is not None:
            src = "S"
        else:
            src = EMPTY
        lines.append(
            f"{r['name']:<20s} {r['attn_kind']:<5s} {elem:>13s} {kv:>11s}  "
            f"{attn:>15s} {six_n:>10s} {share:>9s}  {src}"
        )
    return "\n".join(lines)


def format_moe_table(rows: list[dict], dtype_bytes: int) -> str:
    header = (
        f"{'model':<20s} {'routed':>6s} {'top_k':>5s} {'+shared':>7s} "
        f"{'expert_touch%':>13s}  {'all2all KiB/tok/layer':>21s}"
    )
    lines = [
        f"四、MoE 专家激活与 all-to-all 下界（* = 含教学近似 d_model；{dtype_bytes} B/elem）",
        header,
        "-" * len(header),
    ]
    for r in rows:
        routed = f"{r['n_experts']}" if r["n_experts"] is not None else "?"
        top_k = f"{r['top_k']}" if r["top_k"] is not None else "?"
        shared = f"+{r['n_shared']}"
        touch = f"{r['expert_touch_pct']:.2f}%" if r["expert_touch_pct"] is not None else EMPTY
        if r["all2all_kib"] is not None:
            a2a = f"{r['all2all_kib']:.2f}{'*' if r['all2all_approx'] else ''}"
        else:
            a2a = EMPTY
        lines.append(
            f"{r['name']:<20s} {routed:>6s} {top_k:>5s} {shared:>7s} {touch:>13s}  {a2a:>21s}"
        )
    return "\n".join(lines)


FOOTNOTES = """注:
- * 教学近似：该数字用到了 configs.py 的 approx_fields（SOURCES 未核实的公开 config 常见值），引用前回查官方 config。
- 6N = 6 * active_params（训练每 token FLOPs：前向 2N + 反向 4N）；MoE 用激活参数，不能用总参数。
- attn 训练项/token = 12 * L * d * seq（month_06 一阶公式）；attn% = attn / (6N + attn)，随 seq 线性增长。
- 「—」表示 SOURCES 字段不足，不做猜测；dense 模型 active = total。
- DSA（deepseek-v3.2-exp / deepseek-v3.2）：lightning indexer 选 top-k=2048 KV token，O(L^2) -> O(L*k)；
  SOURCES 未给完整 config，故未计入上表；长上下文下 attention 项远小于 dense。
- KV cache 默认 FP16/BF16 2 B/elem；FP8 KV cache 每元素 1 B（per-token KV 减半，SOURCES §3）。
- DeepSeek-V4 字段版本敏感，引用前回查 model card/docs。
- all-to-all 下界 = 2 * top_k * d_model * dtype_bytes（一个 MoE 层每 token dispatch + combine）；
  忽略路由不均衡、协议开销与本地专家比例，见 month_05_moe/comm_cost.py。
- expert_touch% = (top_k + shared) / routed_experts，只反映专家池稀疏度，不含 attention/embedding。"""


def build_report(configs=None, seq_len: int = REF_SEQ_LEN,
                 dtype_bytes: int = DEFAULT_DTYPE_BYTES) -> str:
    configs = CONFIGS if configs is None else configs
    problems = validate_configs(configs=configs)
    if problems:
        raise ValueError("config table failed validation: " + "; ".join(problems))
    hits, n_hit, n_total = compute_hits(configs=configs, dtype_bytes=dtype_bytes)
    param_rows = build_param_rows(configs=configs)
    compute_rows = build_compute_rows(configs=configs, seq_len=seq_len, dtype_bytes=dtype_bytes)
    moe_rows = build_moe_rows(configs=configs, dtype_bytes=dtype_bytes)
    parts = [
        f"P5 前沿模型 config 估算表（configs={len(configs)}；dtype={dtype_bytes} B/elem；attn seq={seq_len}）",
        "说明: 官方报告值来自 SOURCES.md；标 * 的派生数字含教学近似字段，非 SOURCES 核实。",
        "",
        format_hits(hits, n_hit, n_total),
        "",
        format_param_table(param_rows),
        "",
        format_compute_table(compute_rows, seq_len, dtype_bytes),
        "",
        format_moe_table(moe_rows, dtype_bytes),
        "",
        FOOTNOTES,
    ]
    return "\n".join(parts)


def format_config_table(configs=None) -> str:
    """Config reference table (--table): sourced fields + features + source/note."""
    configs = CONFIGS if configs is None else configs
    header = (
        f"{'model':<20s} {'family':<18s} {'params':<13s} {'experts':<16s} "
        f"{'context':<22s} {'tokens':<12s} conf"
    )
    lines = [
        f"P5 前沿模型 config 对照表（{len(configs)} 条；事实来自 learning_env/SOURCES.md，核查日期 2026-12-06）",
        "approx_fields（教学近似）不进入本表；它们只在派生计算里以 * 标记，或在备注里说明。",
        "",
        header,
        "-" * len(header),
    ]
    for entry in configs:
        f = entry["fields"]
        total = f.get("total_params_b")
        active = f.get("active_params_b")
        if total is not None and active is not None:
            params = f"{total:g}B/{active:g}B"
        elif total is not None:
            params = f"{total:g}B"
        else:
            params = EMPTY
        n_exp = f.get("n_experts")
        top_k = f.get("top_k")
        shared = f.get("n_shared_experts", 0) or 0
        if n_exp is not None:
            experts = f"{n_exp}r/top{top_k}/+{shared}"
        elif top_k is not None:
            experts = f"top{top_k}/+{shared}"
        else:
            experts = EMPTY
        tokens = f"{f['train_tokens_t']}T" if "train_tokens_t" in f else (
            f"{f['dsa_sparse_tokens_b']}B(DSA)" if "dsa_sparse_tokens_b" in f else EMPTY)
        lines.append(
            f"{entry['name']:<20s} {entry['family']:<18s} {params:<13s} {experts:<16s} "
            f"{fmt_context(f):<22s} {tokens:<12s} {entry['confidence']}"
        )
    lines.append("")
    lines.append("架构特征 / 出处 / 备注:")
    for entry in configs:
        lines.append(f"- {entry['name']}: {_special_features(entry)}")
        lines.append(f"    source: {entry['source']}")
        lines.append(f"    note: {entry['note']}")
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="P5 frontier config estimator")
    ap.add_argument("--table", action="store_true", help="print the config reference table")
    ap.add_argument("--hits", action="store_true", help="print only the official-number hit table")
    ap.add_argument("--seq", type=int, default=REF_SEQ_LEN,
                    help=f"reference seq length for attention FLOPs/token (default {REF_SEQ_LEN})")
    ap.add_argument("--dtype-bytes", type=int, default=DEFAULT_DTYPE_BYTES,
                    help="KV cache bytes per element (2=fp16/bf16, 1=fp8)")
    args = ap.parse_args(argv)

    if args.table:
        print(format_config_table())
        return 0
    if args.hits:
        hits, n_hit, n_total = compute_hits(dtype_bytes=args.dtype_bytes)
        print(format_hits(hits, n_hit, n_total))
        return 0
    print(build_report(seq_len=args.seq, dtype_bytes=args.dtype_bytes))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
