"""Frontier MoE config table, active-parameter fractions, and EP all-to-all math.

All model facts are taken from learning_env/SOURCES.md (checked 2026-12-06).
Fields that SOURCES.md does not state are left as None and printed as "?"
instead of being filled from memory. All-to-all numbers are teaching estimates:
tokens, hidden size, dtype and bandwidth are explicit assumptions, not official
model specs. The byte/time formula mirrors month_05_moe/comm_cost.py.
"""
from __future__ import annotations

import json
import os
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ART = os.path.join(HERE, "artifacts")

# Teaching assumptions for the all-to-all estimate (not official numbers).
DEFAULT_TOKENS = 8192
DEFAULT_HIDDEN = 4096
DEFAULT_DTYPE_BYTES = 2          # fp16 / bf16
DEFAULT_BANDWIDTH_GBPS = 400.0   # NDR InfiniBand per GPU

# --------------------------------------------------------------------------- #
# Frontier configurations (grounded in SOURCES.md)
# --------------------------------------------------------------------------- #
FRONTIER_CONFIGS = [
    {
        "name": "DeepSeek-V3",
        "total_b": 671.0, "active_b": 37.0, "from_name": False,
        "routed_experts": 256, "shared_experts": 1, "top_k": 8,
        "balance": "aux-loss-free",
        "source": "arXiv:2412.19437",
        "note": "DeepSeekMoE 细粒度 + shared；aux-loss-free 见 arXiv:2408.15664；EP=64",
    },
    {
        "name": "Qwen3-MoE",
        "total_b": None, "active_b": None, "from_name": False,
        "routed_experts": 128, "shared_experts": 0, "top_k": 8,
        "balance": "—",
        "source": "arXiv:2505.09388",
        "note": "128 experts top-8、无 shared；SOURCES 未给该系列总/激活参数",
    },
    {
        "name": "Qwen3-Next-80B-A3B",
        "total_b": 80.0, "active_b": 3.0, "from_name": True,
        "routed_experts": 512, "shared_experts": 1, "top_k": 10,
        "balance": "—",
        "source": "qwenlm.github.io (2025-09)",
        "note": "512 experts（10 routed + 1 shared）；总/激活取自模型名 80B-A3B",
    },
    {
        "name": "Kimi K2",
        "total_b": 1000.0, "active_b": 32.0, "from_name": False,
        "routed_experts": 384, "shared_experts": 1, "top_k": 8,
        "balance": "—",
        "source": "arXiv:2507.20534",
        "note": "1T/32B；384 routed + 1 shared top-8；15.5T tokens；MLA",
    },
    {
        "name": "GLM-4.5",
        "total_b": 355.0, "active_b": 32.0, "from_name": False,
        "routed_experts": 160, "shared_experts": 1, "top_k": 8,
        "balance": "loss-free balancing",
        "source": "arXiv:2508.06471",
        "note": "355B/32B；160 experts top-8+1；GQA 96/8 + QK-Norm；1 层 MTP",
    },
    {
        "name": "Mixtral 8x7B",
        "total_b": 46.7, "active_b": 12.9, "from_name": False,
        "routed_experts": 8, "shared_experts": 0, "top_k": 2,
        "balance": "aux loss + router z-loss",
        "source": "arXiv:2401.04088",
        "note": "8 experts top-2；Switch aux loss + router z-loss",
    },
    {
        "name": "Switch Transformer",
        "total_b": 1.6, "active_b": None, "from_name": False,
        "routed_experts": 2048, "shared_experts": 0, "top_k": 1,
        "balance": "aux loss",
        "source": "arXiv:2101.03961",
        "note": "top-1 + aux loss；1.6T 参数、2,048 experts（SOURCES 未给激活值）；最高 7× 加速",
    },
    {
        "name": "Llama 4 Scout",
        "total_b": 109.0, "active_b": 17.0, "from_name": False,
        "routed_experts": None, "shared_experts": 1, "top_k": 1,
        "balance": "—",
        "source": "HF blog (2025-04-05)",
        "note": "top-1 MoE + shared expert；routed 专家数 SOURCES 未给",
    },
    {
        "name": "Llama 4 Maverick",
        "total_b": 400.0, "active_b": 17.0, "from_name": False,
        "routed_experts": None, "shared_experts": 1, "top_k": 1,
        "balance": "—",
        "source": "HF blog (2025-04-05)",
        "note": "top-1 MoE + shared expert；routed 专家数 SOURCES 未给",
    },
    {
        "name": "gpt-oss-120b",
        "total_b": 120.0, "active_b": None, "from_name": True,
        "routed_experts": 128, "shared_experts": None, "top_k": 4,
        "balance": "—",
        "source": "OpenAI gpt-oss card (2025-08-05)",
        "note": "128 experts top-4；总参数取自模型名 120b；SOURCES 未给激活参数与 shared",
    },
    {
        "name": "gpt-oss-20b",
        "total_b": 20.0, "active_b": None, "from_name": True,
        "routed_experts": 32, "shared_experts": None, "top_k": 4,
        "balance": "—",
        "source": "OpenAI gpt-oss card (2025-08-05)",
        "note": "32 experts top-4；总参数取自模型名 20b；SOURCES 未给激活参数与 shared",
    },
]

REQUIRED_NAMES = (
    "DeepSeek-V3", "Qwen3-MoE", "Kimi K2", "GLM-4.5", "Mixtral 8x7B",
    "Switch Transformer", "Llama 4 Scout", "Llama 4 Maverick",
    "gpt-oss-120b", "gpt-oss-20b",
)


# --------------------------------------------------------------------------- #
# Formula helpers (same semantics as month_05_moe/comm_cost.py)
# --------------------------------------------------------------------------- #
def dispatch_bytes(tokens: int, hidden: int, top_k: int, dtype_bytes: int = 2) -> int:
    """Bytes sent from each token's home rank to its top-k experts (one layer)."""
    return int(tokens) * int(top_k) * int(hidden) * int(dtype_bytes)


def all_to_all_bytes(
    tokens: int, hidden: int, top_k: int, dtype_bytes: int = 2, combine: bool = True
) -> int:
    """Dispatch + combine traffic; combine sends expert outputs back."""
    total = dispatch_bytes(tokens, hidden, top_k, dtype_bytes)
    return total * (2 if combine else 1)


def transfer_time_ms(total_bytes: int, bandwidth_gbps: float) -> float:
    """Ideal transfer time in milliseconds (1 Gbps = 1e9 bits/s)."""
    return float(total_bytes) * 8.0 / (float(bandwidth_gbps) * 1e9) * 1000.0


def active_fraction(total_b: float, active_b: float) -> float:
    """active / total parameter fraction from SOURCES total/active numbers."""
    if total_b is None or active_b is None or total_b <= 0:
        raise ValueError("total_b and active_b must be positive numbers")
    return float(active_b) / float(total_b)


def active_rows(configs=FRONTIER_CONFIGS) -> list[dict]:
    rows = []
    for c in configs:
        if c["total_b"] is None or c["active_b"] is None:
            continue
        frac = active_fraction(c["total_b"], c["active_b"])
        rows.append({
            "name": c["name"],
            "total_b": c["total_b"],
            "active_b": c["active_b"],
            "active_fraction": frac,
            "total_over_active": c["total_b"] / c["active_b"],
            "from_name": c["from_name"],
        })
    return rows


def a2a_rows(
    configs=FRONTIER_CONFIGS,
    tokens: int = DEFAULT_TOKENS,
    hidden: int = DEFAULT_HIDDEN,
    dtype_bytes: int = DEFAULT_DTYPE_BYTES,
    bandwidth_gbps: float = DEFAULT_BANDWIDTH_GBPS,
) -> list[dict]:
    rows = []
    for c in configs:
        top_k = c["top_k"]
        if top_k is None:
            continue
        disp = dispatch_bytes(tokens, hidden, top_k, dtype_bytes)
        total = all_to_all_bytes(tokens, hidden, top_k, dtype_bytes, combine=True)
        routed = c["routed_experts"]
        avg_load = (tokens * top_k / routed) if routed else None
        rows.append({
            "name": c["name"],
            "top_k": top_k,
            "routed_experts": routed,
            "per_token_kib": top_k * hidden * dtype_bytes / 1024.0,
            "dispatch_mib": disp / 1024.0 ** 2,
            "total_mib": total / 1024.0 ** 2,
            "ideal_ms": transfer_time_ms(total, bandwidth_gbps),
            "avg_tokens_per_expert": avg_load,
            "avg_active_routed_fraction": (top_k / routed) if routed else None,
        })
    return rows


# --------------------------------------------------------------------------- #
# Validation
# --------------------------------------------------------------------------- #
def validate_checks() -> list[tuple[str, bool, str]]:
    """Independent arithmetic/config checks; returns (name, ok, detail)."""
    checks: list[tuple[str, bool, str]] = []

    def add(name: str, ok: bool, detail: str = "") -> None:
        checks.append((name, bool(ok), detail))

    d = dispatch_bytes(8192, 4096, 2, 2)
    total = all_to_all_bytes(8192, 4096, 2, 2, combine=True)
    add("dispatch bytes: 8192 tokens, hidden 4096, top-2, fp16 == 128 MiB",
        d == 134_217_728, f"got {d}")
    add("dispatch+combine == 256 MiB (combine doubles traffic)",
        total == 268_435_456, f"got {total}")
    ms = transfer_time_ms(total, 100.0)
    add("100 Gbps ideal time for 256 MiB == 21.4748 ms",
        abs(ms - 21.47483648) < 1e-6, f"got {ms:.6f}")

    ds3_total = all_to_all_bytes(8192, 4096, 8, 2, combine=True)
    ds3_ms = transfer_time_ms(ds3_total, 400.0)
    add("DeepSeek-V3 top-8: dispatch+combine == 1 GiB, 21.4748 ms @ 400 Gbps",
        ds3_total == 1_073_741_824 and abs(ds3_ms - 21.47483648) < 1e-6,
        f"bytes={ds3_total}, ms={ds3_ms:.6f}")

    frac = active_fraction(671.0, 37.0)
    add("DeepSeek-V3 active fraction == 37/671 (~5.51%)",
        abs(frac - 37.0 / 671.0) < 1e-12, f"got {frac:.6f}")

    af = active_rows()
    add("active fraction in (0, 1) for every config with total/active",
        len(af) >= 6 and all(0.0 < r["active_fraction"] < 1.0 for r in af),
        f"{len(af)} configs")

    topk_ok = True
    for c in FRONTIER_CONFIGS:
        if c["top_k"] is not None and c["routed_experts"] is not None:
            topk_ok = topk_ok and (1 <= c["top_k"] <= c["routed_experts"])
    add("1 <= top_k <= routed_experts wherever both are known", topk_ok)

    names = {c["name"] for c in FRONTIER_CONFIGS}
    missing = [n for n in REQUIRED_NAMES if n not in names]
    add("required frontier configs present", not missing, f"missing={missing}" if missing else f"{len(names)} rows")

    by_name = {c["name"]: c for c in FRONTIER_CONFIGS}

    def fields_ok(name, **kw):
        c = by_name.get(name)
        if c is None:
            return False
        return all(c.get(k) == v for k, v in kw.items())

    grounded = (
        fields_ok("DeepSeek-V3", total_b=671.0, active_b=37.0, routed_experts=256,
                  shared_experts=1, top_k=8)
        and fields_ok("Kimi K2", total_b=1000.0, active_b=32.0, routed_experts=384,
                      shared_experts=1, top_k=8)
        and fields_ok("GLM-4.5", total_b=355.0, active_b=32.0, routed_experts=160,
                      shared_experts=1, top_k=8)
        and fields_ok("Qwen3-MoE", routed_experts=128, shared_experts=0, top_k=8)
        and fields_ok("Mixtral 8x7B", total_b=46.7, active_b=12.9, routed_experts=8,
                      shared_experts=0, top_k=2)
        and fields_ok("Switch Transformer", routed_experts=2048, top_k=1)
        and fields_ok("Llama 4 Scout", total_b=109.0, active_b=17.0, top_k=1, shared_experts=1)
        and fields_ok("Llama 4 Maverick", total_b=400.0, active_b=17.0, top_k=1, shared_experts=1)
        and fields_ok("gpt-oss-120b", routed_experts=128, top_k=4)
        and fields_ok("gpt-oss-20b", routed_experts=32, top_k=4)
    )
    add("SOURCES.md key numbers match (DeepSeek-V3/Kimi/GLM/Qwen3/Mixtral/Switch/Llama4/gpt-oss)",
        grounded)

    a2a = a2a_rows()
    add("all-to-all table covers >= 3 configs and doubles dispatch for combine",
        len(a2a) >= 3 and all(abs(r["total_mib"] - 2 * r["dispatch_mib"]) < 1e-9 for r in a2a),
        f"{len(a2a)} configs")
    return checks


# --------------------------------------------------------------------------- #
# Printing
# --------------------------------------------------------------------------- #
def _fmt_table(headers: list[str], rows: list[list[str]]) -> str:
    widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))
    def line(cells):
        return "  ".join(c.ljust(widths[i]) for i, c in enumerate(cells)).rstrip()
    out = [line(headers), "  ".join("-" * w for w in widths)]
    out.extend(line([str(c) for c in row]) for row in rows)
    return "\n".join(out)


def _fmt_num(v, nd=1):
    return "?" if v is None else f"{v:.{nd}f}"


def main() -> int:
    t0 = time.time()
    print("=" * 78)
    print("1) Frontier MoE configurations (source: learning_env/SOURCES.md)")
    print("=" * 78)
    rows = []
    for c in FRONTIER_CONFIGS:
        r = "?" if c["routed_experts"] is None else str(c["routed_experts"])
        s = "?" if c["shared_experts"] is None else str(c["shared_experts"])
        rows.append([
            c["name"],
            _fmt_num(c["total_b"]),
            _fmt_num(c["active_b"]),
            f"{r}+{s}",
            "?" if c["top_k"] is None else str(c["top_k"]),
            c["balance"],
            c["source"],
        ])
    print(_fmt_table(
        ["Model", "Total B", "Active B", "Experts(r+s)", "top-k", "Balance", "Source"],
        rows,
    ))
    print("\n? = SOURCES.md 未给出，不补数字；— = SOURCES.md 未注明均衡方法。Notes:")
    for c in FRONTIER_CONFIGS:
        print(f"  - {c['name']}: {c['note']}")
    print("  - DeepSeekMoE: 细粒度专家 + shared expert (arXiv:2401.06066)；"
          "aux-loss-free balancing 验证到 3B/200B tokens、V3 采用 (arXiv:2408.15664)")

    print()
    print("=" * 78)
    print("2) Active parameter fraction (active / total from SOURCES numbers)")
    print("=" * 78)
    af = active_rows()
    rows = []
    for r in af:
        star = "*" if r["from_name"] else ""
        rows.append([
            r["name"] + star,
            f"{r['total_b']:g}", f"{r['active_b']:g}",
            f"{r['active_fraction'] * 100:.2f}%",
            f"{r['total_over_active']:.1f}x",
        ])
    print(_fmt_table(["Model", "Total B", "Active B", "Active %", "Total/Active"], rows))
    print("\n* 总/激活参数取自模型名（80B-A3B、120b、20b）。占比只由 SOURCES 的总/激活数字直接相除。")

    print()
    print("=" * 78)
    print(
        f"3) EP all-to-all estimate per MoE layer "
        f"(teaching: tokens={DEFAULT_TOKENS}, hidden={DEFAULT_HIDDEN}, "
        f"fp16={DEFAULT_DTYPE_BYTES}B, bw={DEFAULT_BANDWIDTH_GBPS:.0f} Gbps)"
    )
    print("=" * 78)
    a2a = a2a_rows()
    rows = []
    for r in a2a:
        load = "?" if r["avg_tokens_per_expert"] is None else f"{r['avg_tokens_per_expert']:.1f}"
        rows.append([
            r["name"], str(r["top_k"]), f"{r['per_token_kib']:.0f}",
            f"{r['dispatch_mib']:.0f}", f"{r['total_mib']:.0f}",
            f"{r['ideal_ms']:.2f}", load,
        ])
    print(_fmt_table(
        ["Model", "top-k", "KiB/token", "dispatch MiB", "disp+comb MiB",
         "ideal ms", "avg tok/expert"],
        rows,
    ))
    print("\n公式: dispatch = tokens * top_k * hidden * dtype_bytes; "
          "dispatch+combine = 2x; t_ms = bytes*8/(bw_gbps*1e9)*1000.")
    print("hidden=4096、tokens=8192、400 Gbps 是教学假设，不是官方配置；"
          "shared expert 不参与路由 all-to-all。")
    print("avg tok/expert = tokens*top_k/routed_experts（均匀路由下的平均专家负载）。")
    print("top-8 带宽敏感性（1 GiB dispatch+combine）: " + ", ".join(
        f"{bw:.0f} Gbps -> {transfer_time_ms(all_to_all_bytes(8192, 4096, 8, 2), bw):.2f} ms"
        for bw in (100.0, 400.0, 900.0)
    ))

    print()
    print("=" * 78)
    print("4) Checks")
    print("=" * 78)
    checks = validate_checks()
    fails = 0
    for name, ok, detail in checks:
        if ok:
            print(f"  [PASS] {name}")
        else:
            fails += 1
            print(f"  [FAIL] {name}: {detail}")
    ok_all = fails == 0
    print(f"\n{'All checks PASS' if ok_all else str(fails) + ' check(s) FAILED'}")

    os.makedirs(ART, exist_ok=True)
    artifact = {
        "ok": ok_all,
        "checked": len(checks),
        "failed": fails,
        "checks": [{"name": n, "ok": o, "detail": d} for n, o, d in checks],
        "assumptions": {
            "tokens": DEFAULT_TOKENS, "hidden": DEFAULT_HIDDEN,
            "dtype_bytes": DEFAULT_DTYPE_BYTES, "bandwidth_gbps": DEFAULT_BANDWIDTH_GBPS,
        },
        "active_fractions": af,
        "all_to_all": a2a,
        "elapsed_s": round(time.time() - t0, 3),
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    out_path = os.path.join(ART, "frontier.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(artifact, f, ensure_ascii=False, indent=2)
    print(f"artifact: {out_path}  (elapsed {time.time() - t0:.2f}s)")
    return 0 if ok_all else 1


if __name__ == "__main__":
    raise SystemExit(main())
