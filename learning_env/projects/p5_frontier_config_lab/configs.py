"""P5 frontier config lab: data-driven config table grounded in SOURCES.md.

Schema
------
Each entry is a dict with:
    name, family          : identifiers (ASCII, stable)
    fields                : dict of facts verified in ../../SOURCES.md
    approx_fields         : dict of TEACHING ASSUMPTIONS not listed in SOURCES.md
                            (common public-config values; "教学近似", "以官方 config 为准")
    approx                : True when approx_fields is non-empty
    source                : SOURCES.md section + primary source (arXiv id / blog / model card)
    confidence            : "verified" | "official" | "version_sensitive"
    note                  : caveats a reader must see before quoting numbers

Conventions
-----------
- Params are in billions (B). "n_experts" is the routed expert pool size;
  shared experts are counted separately in "n_shared_experts".
- "attention" labels are free text and only present when SOURCES says something
  about the attention design.
- The module is offline and pure data + validation. estimate.py never treats an
  approx_fields value as a verified fact: any derived number that depends on
  one is labelled "教学近似".
"""
from __future__ import annotations

import math

CONFIDENCE_LEVELS = ("verified", "official", "version_sensitive")

# Models the P5 task card requires; validate_configs() checks they are present.
REQUIRED_MODELS = (
    "deepseek-v2",
    "deepseek-v3",
    "deepseek-v3.2-exp",
    "deepseek-v3.2",
    "deepseek-v4-pro",
    "deepseek-v4-flash",
    "llama-3-8b",
    "llama-3-70b",
    "llama-3-405b",
    "llama-4-scout",
    "llama-4-maverick",
    "qwen3-moe",
    "qwen3-next-80b-a3b",
    "kimi-k2",
    "glm-4.5",
    "minimax-01",
    "gpt-oss-120b",
    "gpt-oss-20b",
    "mixtral-8x7b",
)

CONFIGS = [
    # ------------------------------------------------------------------ #
    # DeepSeek
    # ------------------------------------------------------------------ #
    {
        "name": "deepseek-v2",
        "family": "DeepSeek-V2",
        "fields": {
            "total_params_b": 236.0,
            "active_params_b": 21.0,
            "attention": "mla",
            "mla_latent_dim": 512,
            "mla_rope_dim": 64,
            "mla_cache_elements": 576,  # 512 + 64 per token per layer
            "kv_reduction_vs_67b_pct": 93.3,
            "context_native": 128_000,
            "train_tokens_t": 8.1,
        },
        "approx_fields": {
            # SOURCES.md §5: month_03 uses 60 layers / 128 heads / 512+64 for
            # teaching arithmetic; these are approximations, not verified here.
            "n_layers": 60,
            "n_heads": 128,
            "head_dim": 128,
            "d_model": 5120,
        },
        "approx": True,
        "source": "SOURCES.md §1、§5; arXiv:2405.04434",
        "confidence": "verified",
        "note": (
            "236B/21B、MLA 512+64（576 元素/token/layer）、KV cache 相对 DeepSeek 67B 减少 93.3%、"
            "128K 上下文、8.1T tokens 已核实；层数/头数/d_model 是 month_03 沿用的教学近似（SOURCES §5），"
            "以官方 config 为准。"
        ),
    },
    {
        "name": "deepseek-v3",
        "family": "DeepSeek-V3",
        "fields": {
            "total_params_b": 671.0,
            "active_params_b": 37.0,
            "attention": "mla",
            "n_experts": 256,
            "top_k": 8,
            "n_shared_experts": 1,
            "fp8": True,
            "mtp": True,
            "train_tokens_t": 14.8,
            "gpus": "2048 H800",
            "gpu_hours_m": 2.664,
            "parallel": "PP=16, EP=64, ZeRO-1, no TP",
        },
        "approx_fields": {
            # Common public config values; SOURCES only confirms "MLA".
            "n_layers": 61,
            "n_heads": 128,
            "head_dim": 128,
            "d_model": 7168,
            "mla_latent_dim": 512,
            "mla_rope_dim": 64,
        },
        "approx": True,
        "source": "SOURCES.md §1、§3; arXiv:2412.19437",
        "confidence": "verified",
        "note": (
            "671B/37B、MLA + DeepSeekMoE（256 routed + 1 shared，top-8）+ MTP + FP8、14.8T tokens、"
            "2048 H800 / 约 2.664M GPU-hours、PP=16/EP=64/ZeRO-1/无 TP 已核实；"
            "层数/头数/维度与 MLA 512+64 是公开 config 常见值（SOURCES 未列出），标为教学近似，以官方 config 为准。"
        ),
    },
    {
        "name": "deepseek-v3.2-exp",
        "family": "DeepSeek-V3.2-Exp",
        "fields": {
            "attention": "dsa",
            "dsa_topk": 2048,
            "dsa_warmup_steps": 1000,
            "dsa_sparse_steps": 15000,
            "dsa_sparse_tokens_b": 943.7,
        },
        "approx_fields": {},
        "approx": False,
        "source": "SOURCES.md §1; DeepSeek-V3.2-Exp 技术报告（GitHub deepseek-ai/DeepSeek-V3.2-Exp）",
        "confidence": "verified",
        "note": (
            "DSA（DeepSeek Sparse Attention）用 lightning indexer 选 top-k=2048 个 KV token，"
            "复杂度 O(L^2) -> O(L*k)；1,000 步 dense warmup + 15,000 步稀疏训练（约 943.7B tokens）。"
            "SOURCES 未给出总/激活参数量与层数，本表不填，以官方 config 为准。"
        ),
    },
    {
        "name": "deepseek-v3.2",
        "family": "DeepSeek-V3.2",
        "fields": {
            "attention": "dsa",
            "dsa_topk": 2048,
            "inherits": "deepseek-v3.2-exp",
        },
        "approx_fields": {},
        "approx": False,
        "source": "SOURCES.md §1; arXiv:2512.02556",
        "confidence": "verified",
        "note": (
            "架构与 V3.2-Exp 相同（因此 DSA top-k=2048 沿用后者）；DSA 是相对 V3.1-Terminus 的唯一架构变化。"
            "其余参数/层数字段 SOURCES 未给出，以官方 config 为准。"
        ),
    },
    {
        "name": "deepseek-v4-pro",
        "family": "DeepSeek-V4",
        "fields": {
            "total_params_b": 1600.0,
            "active_params_b": 49.0,
            "attention": "sliding + CSA + HCA interleaved",
            "mhc": True,
            "context_native": 1_000_000,
        },
        "approx_fields": {},
        "approx": False,
        "source": "SOURCES.md §1; HF Transformers DeepSeekV4 docs / DeepSeek-V4 model card（版本敏感，引用前回查）",
        "confidence": "version_sensitive",
        "note": (
            "公开 config/docs 显示：滑窗 + CSA + HCA 交错、mHC 多残差流、1M 上下文；V4-Pro 1.6T/49B。"
            "版本敏感，引用前回查；层数/头数/专家数等以官方 config 为准。"
        ),
    },
    {
        "name": "deepseek-v4-flash",
        "family": "DeepSeek-V4",
        "fields": {
            "total_params_b": 284.0,
            "active_params_b": 13.0,
            "attention": "sliding + CSA + HCA interleaved",
            "mhc": True,
            "context_native": 1_000_000,
        },
        "approx_fields": {},
        "approx": False,
        "source": "SOURCES.md §1; HF Transformers DeepSeekV4 docs / DeepSeek-V4 model card（版本敏感，引用前回查）",
        "confidence": "version_sensitive",
        "note": (
            "同 V4 系列：滑窗 + CSA + HCA 交错、mHC、1M 上下文；V4-Flash 284B/13B。"
            "版本敏感，引用前回查；其余字段以官方 config 为准。"
        ),
    },
    # ------------------------------------------------------------------ #
    # Llama 3 / Llama 4
    # ------------------------------------------------------------------ #
    {
        "name": "llama-3-8b",
        "family": "Llama 3",
        "fields": {
            "total_params_b": 8.0,
            "attention": "gqa",
            "n_heads": 32,
            "n_kv_heads": 8,
            "rope_theta": 500_000,
            "context_extended": 128_000,  # Llama 3.1 extended to 128K
        },
        "approx_fields": {
            "n_layers": 32,
            "head_dim": 128,
            "d_model": 4096,
            "ffn_hidden": 14336,
            "vocab_size": 128_256,
            "tie_weights": False,
        },
        "approx": True,
        "source": "SOURCES.md §2; arXiv:2407.21783",
        "confidence": "verified",
        "note": (
            "GQA 8 KV heads、32/64/128 query heads、RoPE theta 500000、3.1 扩到 128K 已核实；"
            "层数/head_dim/d_model/FFN/vocab 是 Llama 3 公开 config 常见值（SOURCES 未逐项列出），标为教学近似，"
            "以官方 config 为准。"
        ),
    },
    {
        "name": "llama-3-70b",
        "family": "Llama 3",
        "fields": {
            "total_params_b": 70.0,
            "attention": "gqa",
            "n_heads": 64,
            "n_kv_heads": 8,
            "rope_theta": 500_000,
            "context_extended": 128_000,
        },
        "approx_fields": {
            "n_layers": 80,
            "head_dim": 128,
            "d_model": 8192,
            "ffn_hidden": 28672,
            "vocab_size": 128_256,
            "tie_weights": False,
        },
        "approx": True,
        "source": "SOURCES.md §2; arXiv:2407.21783",
        "confidence": "verified",
        "note": (
            "GQA 64 query heads / 8 KV heads、RoPE theta 500000、3.1 扩到 128K 已核实；"
            "层数/head_dim/d_model/FFN/vocab 是 Llama 3 公开 config 常见值（SOURCES 未逐项列出），标为教学近似，"
            "以官方 config 为准。"
        ),
    },
    {
        "name": "llama-3-405b",
        "family": "Llama 3",
        "fields": {
            "total_params_b": 405.0,
            "attention": "gqa",
            "n_heads": 128,
            "n_kv_heads": 8,
            "rope_theta": 500_000,
            "context_extended": 128_000,
        },
        "approx_fields": {
            "n_layers": 126,
            "head_dim": 128,
            "d_model": 16384,
            "ffn_hidden": 53248,
            "vocab_size": 128_256,
            "tie_weights": False,
        },
        "approx": True,
        "source": "SOURCES.md §2; arXiv:2407.21783",
        "confidence": "verified",
        "note": (
            "GQA 128 query heads / 8 KV heads、RoPE theta 500000、3.1 扩到 128K 已核实；"
            "层数/head_dim/d_model/FFN/vocab 是 Llama 3 公开 config 常见值（SOURCES 未逐项列出），标为教学近似，"
            "以官方 config 为准。"
        ),
    },
    {
        "name": "llama-4-scout",
        "family": "Llama 4",
        "fields": {
            "total_params_b": 109.0,
            "active_params_b": 17.0,
            "moe": True,
            "top_k": 1,
            "n_shared_experts": 1,
            "irope": True,
            "irope_rope_per_cycle": 3,
            "irope_nope_per_cycle": 1,
            "irope_chunk": 8192,
        },
        "approx_fields": {},
        "approx": False,
        "source": "SOURCES.md §2; HF blog llama4-release（2025-04-05）",
        "confidence": "official",
        "note": (
            "top-1 MoE + shared expert；iRoPE = 3 层 chunked RoPE（chunk 8192）+ 1 层 NoPE 全注意力；"
            "Scout 109B/17B。SOURCES 未给出层数、头数、routed 专家数、上下文长度，本表不填，以官方 config 为准。"
        ),
    },
    {
        "name": "llama-4-maverick",
        "family": "Llama 4",
        "fields": {
            "total_params_b": 400.0,
            "active_params_b": 17.0,
            "moe": True,
            "top_k": 1,
            "n_shared_experts": 1,
            "irope": True,
            "irope_rope_per_cycle": 3,
            "irope_nope_per_cycle": 1,
            "irope_chunk": 8192,
        },
        "approx_fields": {},
        "approx": False,
        "source": "SOURCES.md §2; HF blog llama4-release（2025-04-05）",
        "confidence": "official",
        "note": (
            "top-1 MoE + shared expert；iRoPE = 3 层 chunked RoPE（chunk 8192）+ 1 层 NoPE 全注意力；"
            "Maverick 400B/17B。SOURCES 未给出层数、头数、routed 专家数、上下文长度，本表不填，以官方 config 为准。"
        ),
    },
    # ------------------------------------------------------------------ #
    # Qwen
    # ------------------------------------------------------------------ #
    {
        "name": "qwen3-moe",
        "family": "Qwen3",
        "fields": {
            "n_experts": 128,
            "top_k": 8,
            "n_shared_experts": 0,
            "qk_norm": True,
            "context_native": 32768,
            "context_extended": 131072,
            "yarn": True,
            "dual_chunk_attention": True,
        },
        "approx_fields": {},
        "approx": False,
        "source": "SOURCES.md §2; arXiv:2505.09388",
        "confidence": "verified",
        "note": (
            "MoE 128 experts top-8、无 shared；全系 QK-Norm；32K 原生，YaRN + Dual Chunk Attention 到 131K。"
            "SOURCES 未给出具体型号参数量（如 MoE 的 235B-A22B），本表不填，以官方 config 为准。"
        ),
    },
    {
        "name": "qwen3-next-80b-a3b",
        "family": "Qwen3-Next",
        "fields": {
            "total_params_b": 80.0,
            "active_params_b": 3.0,  # from the A3B model name
            "n_layers": 48,
            "hybrid": "3:1 Gated DeltaNet : Gated Attention",
            "n_experts": 512,
            "top_k": 10,
            "n_shared_experts": 1,
            "context_native": 262144,
            "context_extended": 1_048_576,
            "yarn": True,
            "mtp": True,
        },
        "approx_fields": {},
        "approx": False,
        "source": "SOURCES.md §2; qwenlm.github.io/blog/qwen3_next（2025-09）",
        "confidence": "official",
        "note": (
            "3:1 Gated DeltaNet/Gated Attention 混合、48 层、512 experts（10 routed + 1 shared）、"
            "262K 原生 / YaRN 到 1M、MTP 已核实；80B/3B 来自型号名（80B-A3B）。"
        ),
    },
    # ------------------------------------------------------------------ #
    # Other frontier open models
    # ------------------------------------------------------------------ #
    {
        "name": "kimi-k2",
        "family": "Kimi K2",
        "fields": {
            "total_params_b": 1000.0,
            "active_params_b": 32.0,
            "attention": "mla",
            "n_experts": 384,
            "top_k": 8,
            "n_shared_experts": 1,
            "train_tokens_t": 15.5,
        },
        "approx_fields": {
            "n_layers": 61,
            "n_heads": 64,
            "head_dim": 128,
            "mla_latent_dim": 512,
            "mla_rope_dim": 64,
        },
        "approx": True,
        "source": "SOURCES.md §2; arXiv:2507.20534",
        "confidence": "verified",
        "note": (
            "1T/32B、384 routed + 1 shared top-8、DeepSeek-V3 风格 MLA、15.5T tokens 已核实；"
            "层数/头数/MLA 维度是公开 config 常见值（SOURCES 未列出），标为教学近似，以官方 config 为准。"
        ),
    },
    {
        "name": "glm-4.5",
        "family": "GLM-4.5",
        "fields": {
            "total_params_b": 355.0,
            "active_params_b": 32.0,
            "n_experts": 160,
            "top_k": 8,
            "n_shared_experts": 1,
            "attention": "gqa",
            "n_heads": 96,
            "n_kv_heads": 8,
            "qk_norm": True,
            "loss_free_balancing": True,
            "mtp": True,
            "mtp_layers": 1,
        },
        "approx_fields": {
            "n_layers": 92,
            "head_dim": 128,
            "d_model": 5120,
        },
        "approx": True,
        "source": "SOURCES.md §2; arXiv:2508.06471",
        "confidence": "verified",
        "note": (
            "355B/32B、160 experts top-8+1、GQA 96/8 + QK-Norm、loss-free balancing + 1 层 MTP 已核实；"
            "层数/head_dim/d_model 是公开 config 常见值（SOURCES 未列出），标为教学近似，以官方 config 为准。"
        ),
    },
    {
        "name": "minimax-01",
        "family": "MiniMax-01",
        "fields": {
            "total_params_b": 456.0,
            "active_params_b": 45.9,
            "n_experts": 32,
            "top_k": 2,
            "hybrid": "7/8 lightning linear attention + 1/8 softmax attention",
            "context_native": 1_000_000,
            "context_infer": 4_000_000,
        },
        "approx_fields": {},
        "approx": False,
        "source": "SOURCES.md §2; arXiv:2501.08313",
        "confidence": "verified",
        "note": (
            "456B/45.9B、32 experts top-2、7/8 lightning linear attention + 1/8 softmax、"
            "1M 训练 / 4M 推理已核实。线性注意力层不保存随序列增长的 KV cache，本表不估算统一 KV 字节数；"
            "层数/宽度以官方 config 为准。"
        ),
    },
    {
        "name": "gpt-oss-120b",
        "family": "gpt-oss",
        "fields": {
            "total_params_b": 120.0,
            "attention": "gqa",
            "n_experts": 128,
            "top_k": 4,
            "sliding_full_alternating": True,
            "attention_sinks": True,
            "yarn": True,
            "yarn_factor": 32,
            "context_extended": 131_072,
        },
        "approx_fields": {},
        "approx": False,
        "source": "SOURCES.md §2; OpenAI gpt-oss model card（2025-08-05）",
        "confidence": "official",
        "note": (
            "GQA；128 experts top-4；滑窗与全注意力交替；attention sinks；YaRN x32 到 128K 已核实。"
            "SOURCES 未给出激活参数量、层数、头数、窗口大小，本表不填，以官方 config 为准。"
        ),
    },
    {
        "name": "gpt-oss-20b",
        "family": "gpt-oss",
        "fields": {
            "total_params_b": 20.0,
            "attention": "gqa",
            "n_experts": 32,
            "top_k": 4,
            "sliding_full_alternating": True,
            "attention_sinks": True,
            "yarn": True,
            "yarn_factor": 32,
            "context_extended": 131_072,
        },
        "approx_fields": {},
        "approx": False,
        "source": "SOURCES.md §2; OpenAI gpt-oss model card（2025-08-05）",
        "confidence": "official",
        "note": (
            "GQA；32 experts top-4；滑窗与全注意力交替；attention sinks；YaRN x32 到 128K 已核实。"
            "SOURCES 未给出激活参数量、层数、头数、窗口大小，本表不填，以官方 config 为准。"
        ),
    },
    {
        "name": "mixtral-8x7b",
        "family": "Mixtral",
        "fields": {
            "total_params_b": 46.7,
            "active_params_b": 12.9,
            "n_experts": 8,
            "top_k": 2,
            "aux_loss": True,
            "router_z_loss": True,
        },
        "approx_fields": {
            # Common public config values; SOURCES only lists 8 experts top-2,
            # 46.7B/12.9B, and aux/z losses. Mixtral has no shared expert.
            "n_layers": 32,
            "n_heads": 32,
            "n_kv_heads": 8,
            "head_dim": 128,
            "d_model": 4096,
            "ffn_hidden": 14336,
            "vocab_size": 32000,
            "tie_weights": False,
        },
        "approx": True,
        "source": "SOURCES.md §2; arXiv:2401.04088",
        "confidence": "verified",
        "note": (
            "8 experts top-2、46.7B/12.9B、Switch aux loss + router z-loss 已核实；"
            "层数/头数（含 GQA 8 KV heads）/维度是 Mixtral 公开 config 常见值（SOURCES 未逐项列出），"
            "标为教学近似，以官方 config 为准。"
        ),
    },
    {
        "name": "jamba",
        "family": "Jamba",
        "fields": {
            "total_params_b": 52.0,
            "active_params_b": 12.0,
            "n_experts": 16,
            "top_k": 2,
            "hybrid": "1 Transformer + 7 Mamba layers",
            "context_native": 262_144,
        },
        "approx_fields": {},
        "approx": False,
        "source": "SOURCES.md §2; arXiv:2403.19887",
        "confidence": "verified",
        "note": "1 层 Transformer + 7 层 Mamba 交错；52B/12B；16 experts top-2；256K。附加条目，用于混合架构对照。",
    },
]

# Extra repo-side anchors (not from SOURCES.md) used by estimate.py's hit counter.
ANCHORS = [
    {
        "model": "llama-3-8b",
        "metric": "kv_cache_kib_per_token",
        "value": 128.0,
        "dtype_bytes": 2,
        "source": (
            "learning_env/scaffold/month_03_attention_variants/README.md "
            "(Llama-3-8B GQA 8K ctx = 1.0 GiB -> 128 KiB/token)"
        ),
    },
]


def get_config(name: str) -> dict:
    """Return the config entry with this name or raise KeyError."""
    for entry in CONFIGS:
        if entry["name"] == name:
            return entry
    known = ", ".join(e["name"] for e in CONFIGS)
    raise KeyError(f"unknown config {name!r}; choose from: {known}")


def validate_configs(configs=None, anchors=None) -> list[str]:
    """Validate schema, provenance fields and numeric invariants.

    Returns a list of human-readable problems; an empty list means valid.
    """
    configs = CONFIGS if configs is None else configs
    anchors = ANCHORS if anchors is None else anchors
    issues: list[str] = []
    seen: set[str] = set()
    required_keys = ("name", "family", "fields", "approx_fields", "approx", "source", "confidence", "note")
    int_keys = (
        "n_layers", "n_heads", "n_kv_heads", "head_dim", "d_model", "ffn_hidden",
        "vocab_size", "top_k", "n_experts", "n_shared_experts",
    )

    for i, entry in enumerate(configs):
        tag = entry.get("name", f"#{i}") if isinstance(entry, dict) else f"#{i}"
        if not isinstance(entry, dict):
            issues.append(f"{tag}: entry must be a dict")
            continue
        for key in required_keys:
            if key not in entry:
                issues.append(f"{tag}: missing key {key!r}")
        name = entry.get("name")
        if not isinstance(name, str) or not name:
            issues.append(f"{tag}: name must be a non-empty string")
        elif name in seen:
            issues.append(f"{tag}: duplicate name")
        else:
            seen.add(name)

        if not isinstance(entry.get("source"), str) or not entry["source"].strip():
            issues.append(f"{tag}: source must be a non-empty string")
        if entry.get("confidence") not in CONFIDENCE_LEVELS:
            issues.append(f"{tag}: confidence {entry.get('confidence')!r} not in {CONFIDENCE_LEVELS}")
        if not isinstance(entry.get("note"), str) or not entry["note"].strip():
            issues.append(f"{tag}: note must be a non-empty string")

        fields = entry.get("fields")
        approx = entry.get("approx_fields")
        if not isinstance(fields, dict) or not fields:
            issues.append(f"{tag}: fields must be a non-empty dict")
            fields = {}
        if not isinstance(approx, dict):
            issues.append(f"{tag}: approx_fields must be a dict")
            approx = {}
        overlap = sorted(set(fields) & set(approx))
        if overlap:
            issues.append(f"{tag}: keys in both fields and approx_fields: {overlap}")
        if approx and entry.get("approx") is not True:
            issues.append(f"{tag}: approx_fields present but approx is not True")
        if approx and "教学近似" not in str(entry.get("note", "")):
            issues.append(f"{tag}: approx entry note must mention 教学近似")

        merged = {**fields, **approx}
        for key, value in merged.items():
            if isinstance(value, bool) or isinstance(value, str):
                continue
            if isinstance(value, (int, float)):
                if not math.isfinite(value):
                    issues.append(f"{tag}: {key} is not finite")
                elif value < 0:
                    issues.append(f"{tag}: {key} is negative")
        for key in int_keys:
            if key in merged and (not isinstance(merged[key], int) or isinstance(merged[key], bool)):
                issues.append(f"{tag}: {key} must be an int")
        if "total_params_b" in merged and "active_params_b" in merged:
            if merged["active_params_b"] > merged["total_params_b"]:
                issues.append(f"{tag}: active_params_b > total_params_b")
        if "n_experts" in merged and "top_k" in merged:
            shared = merged.get("n_shared_experts") or 0
            if not (1 <= merged["top_k"] <= merged["n_experts"]):
                issues.append(f"{tag}: top_k must be in [1, n_experts]")
            if merged["top_k"] + shared > merged["n_experts"]:
                issues.append(f"{tag}: top_k + shared > n_experts")
        if "n_heads" in merged and "n_kv_heads" in merged:
            if merged["n_kv_heads"] < 1 or merged["n_heads"] % merged["n_kv_heads"] != 0:
                issues.append(f"{tag}: n_heads must be divisible by n_kv_heads")
        if "context_native" in merged and "context_extended" in merged:
            if merged["context_extended"] < merged["context_native"]:
                issues.append(f"{tag}: context_extended < context_native")

    missing = [m for m in REQUIRED_MODELS if m not in seen]
    for m in missing:
        issues.append(f"missing required model: {m}")

    for j, anchor in enumerate(anchors):
        atag = f"anchor#{j}"
        if anchor.get("model") not in seen:
            issues.append(f"{atag}: references unknown model {anchor.get('model')!r}")
        if not isinstance(anchor.get("source"), str) or not anchor["source"].strip():
            issues.append(f"{atag}: missing source")
        if not isinstance(anchor.get("value"), (int, float)) or anchor["value"] <= 0:
            issues.append(f"{atag}: value must be a positive number")
        if anchor.get("metric") != "kv_cache_kib_per_token":
            issues.append(f"{atag}: unsupported metric {anchor.get('metric')!r}")
    return issues


if __name__ == "__main__":
    problems = validate_configs()
    print(f"configs={len(CONFIGS)} required={len(REQUIRED_MODELS)} anchors={len(ANCHORS)}")
    if problems:
        for p in problems:
            print(f"  [FAIL] {p}")
        raise SystemExit(1)
    print("  [PASS] config schema, provenance and numeric invariants")
    raise SystemExit(0)
