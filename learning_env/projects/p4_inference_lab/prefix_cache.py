"""P4 inference lab: prefix-cache reuse + paged-allocation simulators.

PrefixCache is a token-level trie of previously seen prompt prefixes. A request
reuses the longest cached prefix (shared system prompt, tool schema, earlier
conversation turns), so only the suffix needs prefill. This mirrors SGLang's
RadixAttention idea (radix tree + LRU) in a tiny deterministic form.

simulate_paged_allocation compares:
- naive contiguous reservation: reserve max_len tokens per request up front
- paged allocation: fixed-size blocks allocated on demand (vLLM PagedAttention)
and reports internal fragmentation. Everything is deterministic and tiny.
"""
from __future__ import annotations

import argparse


def _ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


# --------------------------------------------------------------------------- #
# Prefix / radix cache
# --------------------------------------------------------------------------- #
class PrefixCache:
    """Token-level prefix trie. Each node is one cached token on a path."""

    def __init__(self) -> None:
        self._root: dict = {}
        self._cached_tokens = 0

    def match(self, prompt) -> int:
        """Length of the longest prefix of `prompt` already in the cache."""
        node = self._root
        n = 0
        for tok in prompt:
            nxt = node.get(int(tok))
            if nxt is None:
                break
            node = nxt
            n += 1
        return n

    def insert(self, prompt) -> int:
        """Insert a prompt; returns how many new token nodes were created."""
        node = self._root
        added = 0
        for tok in prompt:
            tok = int(tok)
            nxt = node.get(tok)
            if nxt is None:
                nxt = {}
                node[tok] = nxt
                self._cached_tokens += 1
                added += 1
            node = nxt
        return added

    @property
    def cached_tokens(self) -> int:
        return self._cached_tokens


def simulate_prefix_reuse(prompts):
    """Stream of prompts -> per-request reuse and aggregate prefill savings.

    prefill_savings = reused_tokens / total_prompt_tokens = 1 - computed/total,
    which is the saving vs a no-cache baseline that prefills every prompt fully.
    """
    cache = PrefixCache()
    rows = []
    for i, prompt in enumerate(prompts):
        p = [int(t) for t in prompt]
        reused = cache.match(p)
        added = cache.insert(p)
        rows.append({
            "request": i,
            "prompt_len": len(p),
            "reused": reused,
            "computed": len(p) - reused,
            "new_cache_tokens": added,
            "cache_tokens": cache.cached_tokens,
        })
    total = sum(r["prompt_len"] for r in rows)
    reused_total = sum(r["reused"] for r in rows)
    computed_total = total - reused_total
    return {
        "requests": len(rows),
        "total_prompt_tokens": total,
        "reused_tokens": reused_total,
        "computed_tokens": computed_total,
        "no_cache_prefill_tokens": total,
        "prefill_savings": (reused_total / total) if total else 0.0,
        "unique_cache_tokens": cache.cached_tokens,
        "rows": rows,
    }


def demo_prompts():
    """Deterministic prompt stream with shared system/tool prefixes."""
    system = [100 + i for i in range(16)]   # shared system prompt (16 tokens)
    tool = [200 + i for i in range(8)]      # shared tool schema (8 tokens)

    def user(tag: int, n: int):
        return [tag * 100 + i for i in range(n)]

    a = system + tool + user(1, 6)              # 30
    b = system + tool + user(2, 6)              # 30
    b2 = b + user(3, 4)                         # 34: follow-up on b
    c = system + user(4, 5)                     # 21: reuses system only
    c2 = c + user(5, 3)                         # 24: follow-up on c
    d = system + tool + user(2, 6) + user(6, 2)  # 32: revisits b's prefix
    return [a, b, b2, c, c2, d]


# --------------------------------------------------------------------------- #
# Paged allocator simulation
# --------------------------------------------------------------------------- #
def simulate_paged_allocation(lengths, max_len: int = 128, block_size: int = 16):
    """Naive per-request max-len reservation vs on-demand fixed-block paging."""
    lengths = [int(x) for x in lengths]
    if any(x < 0 for x in lengths):
        raise ValueError("lengths must be non-negative")
    if max_len < max(lengths, default=0):
        raise ValueError("max_len must be >= max(lengths)")
    n = len(lengths)
    used = sum(lengths)

    naive_reserved = n * max_len
    naive_wasted = naive_reserved - used

    blocks = [_ceil_div(x, block_size) for x in lengths]
    paged_blocks = sum(blocks)
    paged_reserved = paged_blocks * block_size
    paged_wasted = paged_reserved - used

    return {
        "requests": n,
        "max_len": max_len,
        "block_size": block_size,
        "used_tokens": used,
        "naive_reserved": naive_reserved,
        "naive_wasted": naive_wasted,
        "naive_frag_ratio": naive_wasted / naive_reserved if naive_reserved else 0.0,
        "paged_blocks": paged_blocks,
        "paged_reserved": paged_reserved,
        "paged_wasted": paged_wasted,
        "paged_frag_ratio": paged_wasted / paged_reserved if paged_reserved else 0.0,
        "max_waste_per_request": block_size - 1,
    }


DEMO_LENGTHS = [5, 40, 17, 70, 33, 9, 52, 128, 12, 24]


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _demo() -> None:
    print("P4 prefix cache / paged allocator demo")

    res = simulate_prefix_reuse(demo_prompts())
    print("\n[1] Prefix cache reuse (shared system/tool prefixes + follow-ups)")
    print(f"  {'req':>3} {'prompt':>6} {'reused':>6} {'computed':>8} {'new_blk':>7} {'cached':>6}")
    for r in res["rows"]:
        print(f"  {r['request']:>3} {r['prompt_len']:>6} {r['reused']:>6} "
              f"{r['computed']:>8} {r['new_cache_tokens']:>7} {r['cache_tokens']:>6}")
    print(f"  totals: prompt={res['total_prompt_tokens']} reused={res['reused_tokens']} "
          f"computed={res['computed_tokens']} (no-cache would prefill {res['no_cache_prefill_tokens']})")
    print(f"  prefill savings: {res['prefill_savings'] * 100:.1f}%  "
          f"(reused/total = {res['reused_tokens']}/{res['total_prompt_tokens']})")
    print(f"  unique cached tokens: {res['unique_cache_tokens']} "
          f"(each new token is prefilled and cached once)")

    alloc = simulate_paged_allocation(DEMO_LENGTHS, max_len=128, block_size=16)
    print("\n[2] Paged allocator vs naive max-len reservation")
    print(f"  requests={alloc['requests']} used_tokens={alloc['used_tokens']} "
          f"max_len={alloc['max_len']} block_size={alloc['block_size']}")
    print(f"  naive contiguous : reserved={alloc['naive_reserved']} wasted={alloc['naive_wasted']} "
          f"fragmentation={alloc['naive_frag_ratio'] * 100:.1f}%")
    print(f"  paged on-demand  : reserved={alloc['paged_reserved']} "
          f"({alloc['paged_blocks']} blocks) wasted={alloc['paged_wasted']} "
          f"fragmentation={alloc['paged_frag_ratio'] * 100:.1f}%")
    print(f"  paged waste per request is at most block_size-1 = {alloc['max_waste_per_request']} tokens")


def main() -> int:
    ap = argparse.ArgumentParser(description="P4 prefix cache / paged allocator demo")
    ap.add_argument("--demo", action="store_true", help="run the deterministic demo")
    args = ap.parse_args()
    if args.demo:
        _demo()
        return 0
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
