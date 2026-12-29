"""P0 BPE lab: from-scratch byte-level BPE (Byte Pair Encoding，字节对编码).

借鉴 CS336 Spring 2026 Assignment 1 的 tokenizer 练习，语料换成内置确定性
mini-English（离线、CPU 上 < 5 s）。

用法（仓库根目录执行；也可先 cd 到本目录）：
    python learning_env/projects/p0_nanogpt_bridge/bpe_lab.py --init
    # 打开 workspace/projects/p0_nanogpt_bridge/bpe_impl.py，
    # 按 docstring 规格补全 train_bpe / encode / decode。
    python learning_env/projects/p0_nanogpt_bridge/bpe_lab.py --check

--init：
    从内嵌模板生成实现骨架（只有签名、PRETOKEN_RE 常量与 docstring，函数体
    raise NotImplementedError），默认写到
    workspace/projects/p0_nanogpt_bridge/bpe_impl.py；已存在时绝不覆盖。
    可用 --impl PATH 改路径。

--check：
    在打包 mini 语料上训练 byte-level BPE，检查词表大小精确、合并列表一致、
    ASCII / UTF-8 往返、合并顺序与重叠合并、预分词边界、压缩比、最长 token、
    无 OOV（Out-of-Vocabulary，词表外）、vocab_size=256 边界等；
    逐行打印 [PASS]/[FAIL]，全过写
    workspace/projects/p0_nanogpt_bridge/bpe_pass.json，退出码 0。
    结束后打印 bytes / char / BPE 三种 tokenizer 的 token 数与隐含随机基线
    ln(V) 对比。任何一项失败或缺少实现文件退出码 1。

说明：模板字符串 STUB_TEMPLATE 里没有参考实现；校验只依赖固定预期值、
恒等式与独立的小例子，先闭卷写完再读本文件。
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
DEFAULT_IMPL = os.path.join(REPO_ROOT, "workspace", "projects", "p0_nanogpt_bridge", "bpe_impl.py")
DEFAULT_JSON = os.path.join(REPO_ROOT, "workspace", "projects", "p0_nanogpt_bridge", "bpe_pass.json")

REQUIRED_FUNCS = ("train_bpe", "encode", "decode")
PRETOKEN_PATTERN = r" ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+"
_PRETOKEN_RE = re.compile(PRETOKEN_PATTERN)

# --------------------------------------------------------------------------- #
# Embedded stub template (interface + spec docstrings only)
# --------------------------------------------------------------------------- #
STUB_TEMPLATE = '''"""P0 BPE 实现（由 bpe_lab.py --init 生成）。

学习规则：先闭卷写（关闭 AI 自动补全），写完再运行：
    python learning_env/projects/p0_nanogpt_bridge/bpe_lab.py --check

只需 Python 标准库（re / collections 等）；字节级 BPE 没有 OOV：
任何 Unicode 字符串都能先转 UTF-8 字节再处理。
"""
from __future__ import annotations

import re

# 预分词正则：train_bpe 与 encode 必须共用这一条规则（按 findall 顺序切 pre-token）。
# 匹配顺序：可选前导空格 + 字母串 | 可选前导空格 + 数字串 |
#           可选前导空格 + 非空白非字母数字串 | 空白串。
PRETOKEN_RE = re.compile(r" ?[A-Za-z]+| ?[0-9]+| ?[^\\sA-Za-z0-9]+|\\s+")


def train_bpe(text: str, vocab_size: int) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    """在 text 上训练 byte-level BPE，返回 (vocab, merges)。

    规格（必须严格按此实现，测试检查词表大小与合并一致性）：
    1) 初始词表 256 个单字节 token：vocab[i] = bytes([i])，i = 0..255。
    2) vocab_size 是最终词表大小上限（包含 256 个基础字节）：
           - vocab_size < 256 -> 抛 ValueError；
           - vocab_size == 256 -> merges 为空列表；
           - 最多做 vocab_size - 256 次合并；若提前没有任何相邻对则停止
             （此时 len(vocab) < vocab_size 是允许的）。
    3) 预分词：用 PRETOKEN_RE.findall(text) 得到 pre-token 序列（保持顺序）。
       统计相同 pre-token 的出现次数（频率表）；每个 pre-token 转成 UTF-8 bytes
       后拆成单字节 token 列表。合并只发生在 pre-token 内部，不跨 pre-token 边界。
    4) 重复直到完成 vocab_size - 256 次合并：
       a) 对每个唯一 pre-token 的当前 token 序列，统计所有相邻 token 对 (a, b)
          的出现次数（按该 pre-token 在语料中的出现次数加权；同一 pre-token 内
          多次出现分别计数）；
       b) 选出频次最高的对；频次并列时取字典序最大的对 (a, b)：
          Python 语义 max(items, key=lambda kv: (kv[1], kv[0]))[0]，其中 bytes
          按字节值比较、元组先比 a 再比 b（例如 (b"ba", b"a") > (b"a", b"c")）；
       c) 对该 pre-token 的当前序列从左到右扫描，把不重叠的相邻 (a, b) 合并为
          a + b（如 [a, a, a] 合并 (a, a) 得到 [aa, a]）；所有 pre-token 都更新；
       d) 新 token 的 id 为 256 + len(merges)（依次 256, 257, ...），
          vocab[new_id] = a + b，merges.append((a, b))。
    返回：
        vocab: dict[int, bytes]，键为 0..len(vocab)-1 的连续整数；
               0..255 是单字节，之后按合并创建顺序是合并后的 bytes。
        merges: list[tuple[bytes, bytes]]，顺序即创建顺序。
    """
    raise NotImplementedError


def encode(text: str, vocab: dict[int, bytes], merges: list[tuple[bytes, bytes]]) -> list[int]:
    """用训练好的 byte-level BPE 把文本编码为 token id 列表。

    规格：
    1) 用 PRETOKEN_RE.findall(text) 预分词（与 train_bpe 相同）。
       空字符串返回 []。
    2) 每个 pre-token 转 UTF-8 bytes，拆成单字节 token 列表（bytes 对象，
       如 b"t"）；不同 pre-token 独立处理，不跨边界合并。
    3) 按 merges 的创建顺序依次应用每条合并 (a, b)：从左到右扫描当前 token 序列，
       把不重叠的相邻 (a, b) 替换为 a + b；同一位置不重复重叠
       （例如 [a, a, a] 应用 (a, a) -> [aa, a]；[a, a, a, a] -> [aa, aa]）。
    4) 全部 merges 应用完后，把每个 bytes token 用 vocab 反查为 int id
       （bytes -> id），按 pre-token 顺序拼接返回。
    注意：按 merges 顺序应用，而不是贪心最长匹配；例如 merges 为
          [(b"b", b"c"), (b"a", b"b")] 时 encode("abc") 得 [a, bc]，不是 [ab, c]。
    字节级：任意 Unicode 字符串都可用（UTF-8 总能编码，无 OOV）。
    """
    raise NotImplementedError


def decode(ids: list[int], vocab: dict[int, bytes]) -> str:
    """把 token id 列表解码回字符串。

    规格：按 ids 顺序把 vocab[id] 的 bytes 拼接成完整字节串，再以 UTF-8 解码，
    非法字节用 errors="replace" 替换为 U+FFFD（不要逐 token 单独 decode）。
    decode([]) 返回 ""。
    """
    raise NotImplementedError
'''


# --------------------------------------------------------------------------- #
# Built-in deterministic mini-English corpus (small, offline, ASCII)
# --------------------------------------------------------------------------- #
CORPUS_SENTENCES = (
    "the cat sees the red fish.",
    "the dog likes the small bird.",
    "the fox chases the old frog.",
    "the frog finds the warm sun.",
    "the bird sees the moon in the park.",
    "the fish likes the lake by the hill.",
    "the cat is soft and small.",
    "the dog is big and warm.",
    "a frog sees a fish today.",
    "again the bird likes the red sun.",
    "the small cat chases the big dog.",
    "the old fish finds the soft frog.",
)
CORPUS_REPEATS = 4
CORPUS = "\n".join(s for _ in range(CORPUS_REPEATS) for s in CORPUS_SENTENCES) + "\n"
TRAIN_VOCAB_SIZE = 320  # 256 base bytes + 64 merges

HELD_OUT_ASCII = (
    "the small frog chases the red bird by the lake.\n"
    "today the cat finds a warm sun on the hill.\n"
    "a fish sees the moon and the dog is old.\n"
)
HELD_OUT_UTF8 = (
    "café — the fox likes the warm sun. 你好，世界！\n"
    "naïve résumé: 12 € / 3 ≈ 4; emoji 🚀🐸\n"
    "the bird chases a small fish again.\n"
)
ARBITRARY_UNICODE = "日本語テキスト — Ω≈ç√∫˜µ≤≥÷ 🐍✓\n"


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _full_byte_vocab() -> dict[int, bytes]:
    return {i: bytes([i]) for i in range(256)}


def _trained_cached(impl) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    cache = getattr(impl, "_p0_bpe_cache", None)
    if cache is None:
        cache = impl.train_bpe(CORPUS, TRAIN_VOCAB_SIZE)
        setattr(impl, "_p0_bpe_cache", cache)
    return cache


def _ids_in_vocab(ids, vocab) -> bool:
    return all(isinstance(i, int) and not isinstance(i, bool) and i in vocab for i in ids)


def _train_minimal(impl, text: str, size: int):
    """Run train_bpe and normalize common return containers for assertions."""
    out = impl.train_bpe(text, size)
    assert isinstance(out, tuple) and len(out) == 2, "train_bpe must return (vocab, merges)"
    vocab, merges = out
    assert isinstance(vocab, dict), f"vocab must be dict, got {type(vocab).__name__}"
    assert isinstance(merges, list), f"merges must be list, got {type(merges).__name__}"
    return vocab, merges


# --------------------------------------------------------------------------- #
# Tests
# --------------------------------------------------------------------------- #
def _test_interface(impl) -> str:
    missing = [name for name in REQUIRED_FUNCS if not callable(getattr(impl, name, None))]
    assert not missing, f"missing callables: {', '.join(missing)}"
    return "train_bpe / encode / decode present"


def _test_vocab_size_and_types(impl) -> str:
    vocab, merges = _trained_cached(impl)
    n = TRAIN_VOCAB_SIZE
    assert len(vocab) == n, f"len(vocab)={len(vocab)}, expected exact vocab_size={n}"
    assert len(merges) == n - 256, f"len(merges)={len(merges)}, expected {n - 256}"
    assert set(vocab.keys()) == set(range(n)), "vocab keys must be contiguous 0..len-1"
    assert all(isinstance(k, int) for k in vocab.keys()), "vocab keys must be int"
    assert all(isinstance(v, bytes) for v in vocab.values()), "vocab values must be bytes"
    for i in range(256):
        assert vocab[i] == bytes([i]), f"vocab[{i}] must be bytes([{i}])"
    for i, pair in enumerate(merges):
        assert isinstance(pair, tuple) and len(pair) == 2, f"merge {i} must be a 2-tuple"
        assert isinstance(pair[0], bytes) and isinstance(pair[1], bytes), f"merge {i} parts must be bytes"
    return f"vocab={len(vocab)} exact, merges={len(merges)}, base 0..255 intact"


def _test_merge_consistency(impl) -> str:
    vocab, merges = _trained_cached(impl)
    # id -> bytes reverse lookup; also confirm merged tokens are new unique byte strings here
    values = list(vocab.values())
    assert len(set(values)) == len(values), "duplicate byte strings in vocab on this corpus"
    bytes_to_id = {b: i for i, b in vocab.items()}
    seen_pairs: set[tuple[bytes, bytes]] = set()
    for i, (a, b) in enumerate(merges):
        new_id = 256 + i
        assert vocab[new_id] == a + b, f"vocab[{new_id}] != merge {i} ({a!r} + {b!r})"
        assert a in bytes_to_id and b in bytes_to_id, f"merge {i} uses token not in vocab"
        assert bytes_to_id[a] < new_id and bytes_to_id[b] < new_id, (
            f"merge {i} uses a token created after it"
        )
        assert (a, b) not in seen_pairs, f"duplicate merge pair at {i}: {a!r} {b!r}"
        seen_pairs.add((a, b))
    assert len(merges) == TRAIN_VOCAB_SIZE - 256, "merge count mismatch"
    return f"{len(merges)} merges consistent (vocab[256+i] == a+b, components earlier, unique pairs)"


def _test_determinism_and_tiebreak(impl) -> str:
    v1, m1 = _trained_cached(impl)
    v2, m2 = _train_minimal(impl, CORPUS, TRAIN_VOCAB_SIZE)
    assert v1 == v2 and m1 == m2, "train_bpe is not deterministic on identical input"
    assert len(m1) == TRAIN_VOCAB_SIZE - 256

    # Tiny tie-break + pre-tokenization example: "ab ac" -> pre-tokens ["ab", " ac"].
    # Pairs: (a,b)=1, (a,c)=1, (b" ",a)=1; lexicographically greatest pair is (a, c).
    # If pre-tokenization were skipped, (b"b", b" ") would win instead.
    vocab1, merges1 = _train_minimal(impl, "ab ac", 257)
    assert merges1 == [(b"a", b"c")], f"tie-break/pre-tokenization wrong: merges={merges1}"
    assert vocab1[256] == b"ac" and len(vocab1) == 257
    vocab2, merges2 = _train_minimal(impl, "ab ac", 258)
    assert merges2 == [(b"a", b"c"), (b"a", b"b")], f"second merge wrong: merges={merges2}"
    assert vocab2[257] == b"ab" and len(vocab2) == 258
    return "deterministic; tie-break picks (a,c) then (a,b); respects pre-token boundary"


def _test_ascii_roundtrip(impl) -> str:
    vocab, merges = _trained_cached(impl)
    ids = impl.encode(HELD_OUT_ASCII, vocab, merges)
    assert isinstance(ids, list), f"encode must return list, got {type(ids).__name__}"
    assert len(ids) > 0, "encode returned empty list for non-empty text"
    assert _ids_in_vocab(ids, vocab), "encode produced ids outside vocab"
    text = impl.decode(ids, vocab)
    assert text == HELD_OUT_ASCII, f"ASCII roundtrip failed: {text!r}"
    assert impl.encode("", vocab, merges) == [], "encode('') must be []"
    assert impl.decode([], vocab) == "", "decode([]) must be ''"
    assert impl.decode(ids[:0], vocab) == ""
    return f"{len(ids)} tokens for {len(HELD_OUT_ASCII)} chars; empty roundtrip ok"


def _test_utf8_roundtrip(impl) -> str:
    vocab, merges = _trained_cached(impl)
    for label, text in (("held-out UTF-8", HELD_OUT_UTF8), ("arbitrary unicode", ARBITRARY_UNICODE)):
        ids = impl.encode(text, vocab, merges)
        assert len(ids) > 0 and _ids_in_vocab(ids, vocab), f"{label}: bad ids"
        out = impl.decode(ids, vocab)
        assert out == text, f"{label}: roundtrip failed: {out!r}"
    # bytes always representable -> no OOV; also invalid single byte decodes with U+FFFD
    assert impl.decode([0xFF], vocab) == "\ufffd", "decode must concatenate bytes then decode(errors='replace')"
    return "UTF-8 + arbitrary unicode roundtrip exact; 0xFF -> U+FFFD"


def _test_merge_order_custom(impl) -> str:
    # (a) merge order matters: [(b,c), (a,b)] on "abc" -> a + bc = [97, 257], not greedy "ab" + c
    v_a = _full_byte_vocab()
    v_a[256] = b"ab"
    v_a[257] = b"bc"
    merges_a = [(b"b", b"c"), (b"a", b"b")]
    ids_a = impl.encode("abc", v_a, merges_a)
    assert ids_a == [97, 257], f"expected merge-order [a, bc] = [97, 257], got {ids_a}"

    # (b) opposite order: [(a,b), (b,c)] -> ab + c = [256, 99]
    v_b = _full_byte_vocab()
    v_b[256] = b"ab"
    v_b[257] = b"bc"
    merges_b = [(b"a", b"b"), (b"b", b"c")]
    ids_b = impl.encode("abc", v_b, merges_b)
    assert ids_b == [256, 99], f"expected [ab, c] = [256, 99], got {ids_b}"

    # (c) non-overlapping left-to-right: "aaa" with (a,a) -> [aa, a]; "aaaa" -> [aa, aa]
    v_c = _full_byte_vocab()
    v_c[256] = b"aa"
    merges_c = [(b"a", b"a")]
    assert impl.encode("aaa", v_c, merges_c) == [256, 97], impl.encode("aaa", v_c, merges_c)
    assert impl.encode("aaaa", v_c, merges_c) == [256, 256], impl.encode("aaaa", v_c, merges_c)

    # (d) chained merges: t+h -> th, th+e -> the
    v_d = _full_byte_vocab()
    v_d[256] = b"th"
    v_d[257] = b"the"
    merges_d = [(b"t", b"h"), (b"th", b"e")]
    assert impl.encode("the", v_d, merges_d) == [257]
    assert impl.decode([257], v_d) == "the"

    # (e) pre-token boundaries: "ab cd" pre-tokens are ["ab", " cd"]; merge (b"b", b" ")
    # must NOT fire across the boundary, while (c, d) inside " cd" does.
    v_e = _full_byte_vocab()
    v_e[256] = b"b "
    v_e[257] = b"cd"
    merges_e = [(b"b", b" "), (b"c", b"d")]
    ids_e = impl.encode("ab cd", v_e, merges_e)
    assert ids_e == [97, 98, 32, 257], f"pre-token boundary crossed: {ids_e}"
    return "merge order, left-to-right overlaps, chain, pre-token boundary"


def _test_encode_applies_all_merges(impl) -> str:
    vocab, merges = _trained_cached(impl)
    ids_corpus = impl.encode(CORPUS, vocab, merges)
    assert _ids_in_vocab(ids_corpus, vocab), "corpus ids outside vocab"
    assert impl.decode(ids_corpus, vocab) == CORPUS, "corpus roundtrip failed"
    # A complete encoding has no adjacent token pair that is still an unapplied merge.
    merge_set = set(merges)
    for left, right in zip(ids_corpus, ids_corpus[1:]):
        pair = (vocab[left], vocab[right])
        assert pair not in merge_set, f"merge {pair!r} was not applied to corpus encoding"
    # Encoding the same text twice is deterministic.
    assert impl.encode(CORPUS, vocab, merges) == ids_corpus, "encode not deterministic"
    return f"corpus -> {len(ids_corpus)} ids, no unapplied adjacent merge pair"


def _test_vocab_size_edges(impl) -> str:
    vocab256, merges256 = _train_minimal(impl, CORPUS, 256)
    assert len(vocab256) == 256 and merges256 == [], "vocab_size=256 must give 256 bytes and no merges"
    ids = impl.encode("the cat", vocab256, merges256)
    assert ids == list(b"the cat"), f"no-merge encode should be raw UTF-8 byte ids, got {ids}"
    assert impl.decode(ids, vocab256) == "the cat"
    for bad in (255, 200, 0, -1):
        try:
            impl.train_bpe("abc abc", bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"vocab_size={bad} should raise ValueError")
    return "vocab_size=256 -> identity bytes; vocab_size<256 -> ValueError"


def _test_compression(impl) -> str:
    vocab, merges = _trained_cached(impl)
    n_bytes = len(CORPUS.encode("utf-8"))
    ids_corpus = impl.encode(CORPUS, vocab, merges)
    ratio_corpus = len(ids_corpus) / n_bytes
    assert len(ids_corpus) < n_bytes, f"no compression on corpus: {len(ids_corpus)} vs {n_bytes} bytes"
    assert ratio_corpus <= 0.70, f"corpus compression too weak: ratio={ratio_corpus:.3f}"

    n_held = len(HELD_OUT_ASCII.encode("utf-8"))
    ids_held = impl.encode(HELD_OUT_ASCII, vocab, merges)
    ratio_held = len(ids_held) / n_held
    assert len(ids_held) < n_held, f"no compression on held-out ASCII: {len(ids_held)} vs {n_held}"
    assert ratio_held <= 0.90, f"held-out compression too weak: ratio={ratio_held:.3f}"
    return (f"corpus {len(ids_corpus)}/{n_bytes} tokens ({ratio_corpus:.3f}x); "
            f"held-out {len(ids_held)}/{n_held} ({ratio_held:.3f}x)")


def _test_longest_token_sanity(impl) -> str:
    vocab, merges = _trained_cached(impl)
    pretokens = _PRETOKEN_RE.findall(CORPUS)
    max_pretoken_bytes = max(len(p.encode("utf-8")) for p in pretokens)
    lengths = {i: len(b) for i, b in vocab.items()}
    max_len = max(lengths.values())
    assert max_len >= 3, f"expected multi-byte merges (max token len {max_len}); merges={len(merges)}"
    assert max_len <= max_pretoken_bytes, (
        f"token length {max_len} exceeds longest pre-token ({max_pretoken_bytes} bytes): "
        "merges crossed a pre-token boundary"
    )
    assert all(len(b) >= 1 for b in vocab.values()), "empty token in vocab"
    long_ids = [i for i, b in vocab.items() if len(b) == max_len]
    ids_corpus = impl.encode(CORPUS, vocab, merges)
    assert any(i in ids_corpus for i in long_ids), "longest vocabulary token never appears in corpus encoding"
    longest = vocab[long_ids[0]]
    shown = longest.decode("utf-8", errors="replace")
    return f"longest token {shown!r} ({max_len} bytes, <= max pre-token {max_pretoken_bytes}); appears in encoding"


TEST_SPECS = [
    ("interface: train_bpe / encode / decode callable", _test_interface),
    ("train_bpe: exact vocab size, contiguous ids, base bytes 0..255", _test_vocab_size_and_types),
    ("merges: vocab[256+i]==a+b, components created earlier, unique pairs", _test_merge_consistency),
    ("determinism + tie-break (lexicographically greatest) + pre-token boundary", _test_determinism_and_tiebreak),
    ("encode/decode: held-out ASCII roundtrip + empty string", _test_ascii_roundtrip),
    ("encode/decode: held-out UTF-8 + arbitrary unicode roundtrip (no OOV)", _test_utf8_roundtrip),
    ("encode: merge order, overlapping merges, chains, pre-token boundary", _test_merge_order_custom),
    ("encode: applies all merges (no adjacent merge pair left), deterministic", _test_encode_applies_all_merges),
    ("vocab_size=256 identity bytes; vocab_size<256 raises ValueError", _test_vocab_size_edges),
    ("compression: BPE tokens < bytes on corpus and held-out ASCII", _test_compression),
    ("longest token: multi-byte, within pre-token length, appears in encoding", _test_longest_token_sanity),
]


# --------------------------------------------------------------------------- #
# bytes / char / BPE comparison
# --------------------------------------------------------------------------- #
def build_comparison(impl) -> dict | None:
    try:
        vocab, merges = _trained_cached(impl)
        ids = impl.encode(CORPUS, vocab, merges)
    except Exception:  # noqa: BLE001
        return None
    n_chars = len(CORPUS)
    n_bytes = len(CORPUS.encode("utf-8"))
    n_bpe = len(ids)
    char_vocab = len(set(CORPUS))
    ln_bytes = math.log(256)
    ln_char = math.log(char_vocab)
    ln_bpe = math.log(len(vocab))
    data = {
        "corpus_chars": n_chars,
        "corpus_bytes": n_bytes,
        "unique_chars": char_vocab,
        "bytes": {"vocab": 256, "tokens": n_bytes, "ln_v": ln_bytes},
        "char": {"vocab": char_vocab, "tokens": n_chars, "ln_v": ln_char},
        "bpe": {"vocab": len(vocab), "tokens": n_bpe, "ln_v": ln_bpe, "merges": len(merges)},
        "ln_v_diff_bpe_vs_char": ln_bpe - ln_char,
        "ln_v_diff_bpe_vs_bytes": ln_bpe - ln_bytes,
        "per_char_baseline": {
            "bytes": ln_bytes * n_bytes / n_chars,
            "char": ln_char,
            "bpe": ln_bpe * n_bpe / n_chars,
        },
    }
    return data


def print_comparison(data: dict | None) -> None:
    if data is None:
        print("\n（实现尚未可运行，跳过 bytes/char/BPE 对比。）")
        return
    n_chars = data["corpus_chars"]
    n_bytes = data["corpus_bytes"]
    print("\n=== 小对比：bytes / char / BPE（打包 mini 语料）===")
    print(f"语料: {n_chars} 字符 / {n_bytes} UTF-8 字节 / 唯一字符 {data['unique_chars']}")
    print(f"{'tokenizer':<10}{'V':>6}{'tokens':>9}{'tok/char':>10}{'ln(V)':>10}{'ln(V)*tok/char':>16}")
    for name, label in (("bytes", "bytes"), ("char", "char"), ("bpe", "BPE")):
        row = data[name]
        tpc = row["tokens"] / n_chars
        per_char = row["ln_v"] * tpc
        print(f"{label:<10}{row['vocab']:>6}{row['tokens']:>9}{tpc:>10.3f}{row['ln_v']:>10.4f}{per_char:>16.4f}")
    print(
        f"隐含随机基线 ln(V) 差值：ln(V_BPE)-ln(V_char) = {data['ln_v_diff_bpe_vs_char']:+.4f} nats/token；"
        f"ln(V_BPE)-ln(V_bytes) = {data['ln_v_diff_bpe_vs_bytes']:+.4f} nats/token"
    )
    comp = n_chars / max(1, data["bpe"]["tokens"])
    print(
        f"BPE 把语料从 {n_chars} 个字节/字符 token 压到 {data['bpe']['tokens']} 个（{comp:.2f} 字符/token）；"
        f"token 级基线更高，但每字符随机基线 = ln(V)*tok/char："
        f"char {data['per_char_baseline']['char']:.4f} -> BPE {data['per_char_baseline']['bpe']:.4f} nats/char。"
    )
    print("注意：不同 tokenizer 的 loss 单位不同（每 token vs 每字符），不能直接比较绝对 loss；先对齐基线 ln(V)。")


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def cmd_init(target: str) -> int:
    if os.path.exists(target):
        print(f"[SKIP] 已存在，未覆盖: {target}")
        print("      要重新生成可先自行备份并删除该文件，再运行 --init。")
        return 0
    os.makedirs(os.path.dirname(os.path.abspath(target)), exist_ok=True)
    with open(target, "w", encoding="utf-8") as f:
        f.write(STUB_TEMPLATE)
    print(f"[OK] 已生成 BPE 实现骨架: {target}")
    print("下一步：")
    print("  1) 先闭卷写（关闭 AI 自动补全），按 docstring 规格补全 train_bpe / encode / decode；")
    print("  2) 完成后运行: python learning_env/projects/p0_nanogpt_bridge/bpe_lab.py --check")
    print("  3) 全过写 workspace/projects/p0_nanogpt_bridge/bpe_pass.json 并打印 tokenizer 对比。")
    return 0


def _write_json(path: str, data: dict) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def _load_impl(path: str):
    spec = importlib.util.spec_from_file_location("p0_bpe_impl", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load module from {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["p0_bpe_impl"] = mod
    spec.loader.exec_module(mod)
    return mod


def cmd_check(impl_path: str, json_path: str) -> int:
    t0 = time.time()
    if not os.path.exists(impl_path):
        print(f"[ERROR] 找不到实现文件: {impl_path}")
        print("用法：")
        print("  1) python learning_env/projects/p0_nanogpt_bridge/bpe_lab.py --init")
        print(f"  2) 打开并补全 {impl_path}（按 docstring 规格写 train_bpe / encode / decode）")
        print("  3) python learning_env/projects/p0_nanogpt_bridge/bpe_lab.py --check")
        print("规则：先闭卷写（关闭 AI 自动补全），再看参考实现。")
        return 1

    print(f"P0 BPE lab check | impl={impl_path}")
    print(f"打包语料: {len(CORPUS)} chars, vocab_size={TRAIN_VOCAB_SIZE} (256 bytes + {TRAIN_VOCAB_SIZE - 256} merges)")
    results: list[dict] = []
    fails: list[str] = []
    try:
        impl = _load_impl(impl_path)
    except Exception as exc:  # noqa: BLE001
        print(f"  [FAIL] import implementation: {type(exc).__name__}: {exc}")
        _write_json(json_path, {
            "passed": False,
            "checks_passed": 0,
            "checks_total": len(TEST_SPECS),
            "impl": impl_path,
            "wall_time_s": round(time.time() - t0, 3),
            "results": [{"name": "import implementation", "passed": False, "detail": f"{type(exc).__name__}: {exc}"}],
        })
        print(f"\n0/{len(TEST_SPECS)} PASS；导入失败，先修语法/顶层错误。")
        return 1

    passed = 0
    for name, fn in TEST_SPECS:
        try:
            detail = fn(impl)
            print(f"  [PASS] {name}" + (f" ({detail})" if detail else ""))
            results.append({"name": name, "passed": True, "detail": detail or ""})
            passed += 1
        except NotImplementedError as exc:
            msg = f"NotImplementedError: {exc or '函数体尚未实现'}"
            print(f"  [FAIL] {name}: {msg}")
            results.append({"name": name, "passed": False, "detail": msg})
            fails.append(name)
        except Exception as exc:  # noqa: BLE001
            msg = f"{type(exc).__name__}: {exc}"
            print(f"  [FAIL] {name}: {msg}")
            results.append({"name": name, "passed": False, "detail": msg})
            fails.append(name)

    comparison = build_comparison(impl)
    print_comparison(comparison)

    total = len(TEST_SPECS)
    ok = not fails
    elapsed = time.time() - t0
    payload = {
        "passed": ok,
        "checks_passed": passed,
        "checks_total": total,
        "impl": impl_path,
        "wall_time_s": round(elapsed, 3),
        "badge": "bpe",
        "comparison": comparison,
        "results": results,
    }
    try:
        _write_json(json_path, payload)
    except OSError as exc:
        print(f"  [WARN] 无法写入 {json_path}: {exc}")

    if fails:
        print(f"\n{passed}/{total} PASS，{len(fails)} 项 FAIL（{elapsed:.2f}s）。")
        print(f"修好后重跑 --check；失败详情已写入 {json_path}。")
        return 1
    print(f"\nAll checks PASS ({passed}/{total}, {elapsed:.2f}s)")
    print(f"[BADGE] BPE 练习通过：{json_path}")
    print("附加记录独立于 L1-L4，不影响原里程碑计分板。")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="P0 byte-level BPE lab (from-scratch tokenizer exercise)")
    ap.add_argument("--init", action="store_true", help="create the stub implementation (never overwrites)")
    ap.add_argument("--check", action="store_true", help="run the fixed BPE tests + tokenizer comparison")
    ap.add_argument("--impl", default=None,
                    help="implementation path (default: workspace/projects/p0_nanogpt_bridge/bpe_impl.py; "
                         "also used as target for --init)")
    ap.add_argument("--json", default=None,
                    help="where --check writes the pass JSON (default: workspace/projects/p0_nanogpt_bridge/bpe_pass.json)")
    args = ap.parse_args(argv)

    impl_path = os.path.abspath(args.impl) if args.impl else DEFAULT_IMPL
    json_path = os.path.abspath(args.json) if args.json else DEFAULT_JSON

    if args.init and args.check:
        rc = cmd_init(impl_path)
        if os.path.exists(impl_path):
            return cmd_check(impl_path, json_path)
        return rc
    if args.init:
        return cmd_init(impl_path)
    if args.check:
        return cmd_check(impl_path, json_path)

    ap.print_help()
    print("\n快速开始：")
    print("  python learning_env/projects/p0_nanogpt_bridge/bpe_lab.py --init")
    print("  # 闭卷补全 bpe_impl.py 后：")
    print("  python learning_env/projects/p0_nanogpt_bridge/bpe_lab.py --check")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
