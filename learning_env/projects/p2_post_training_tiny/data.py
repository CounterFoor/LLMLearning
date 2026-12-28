"""Deterministic synthetic task for P2: 2-digit + 1-digit addition with carry.

Task
----
Prompt      : [BOS, a, b, PLUS, c, SEP]   (6 tokens), e.g. "47+5"
Answer      : three digits of 10*a + b + c, e.g. "052"   (3 tokens)
Reward       : rule-based (verifiable): exact match of all 3 digits,
               plus a small format bonus when every sampled token is a digit.

There are 1000 unique prompts (a in 0..9, b in 0..9, c in 0..9). The answer
range 000..108 forces the model to learn carries; a fixed seeded shuffle
splits the prompts into four disjoint sets:

    sft_train 400 | sft_val 100 | pref_train 300 | pref_val 200

Preference pairs use chosen = correct answer, rejected = off-by-one answer
(result - 1, or result + 1 when result == 0): the classic "almost right"
arithmetic failure. Random exact-match accuracy is 1/1000 = 0.001.

Vocabulary (13 tokens): 0..9 digits, BOS=10, SEP=11, PLUS=12.
"""
from __future__ import annotations

import random
from dataclasses import dataclass

VOCAB_SIZE = 13
BOS, SEP, PLUS = 10, 11, 12
DIGIT_IDS = tuple(range(10))
PROMPT_LEN = 6
ANSWER_LEN = 3
TASK_NAME = "add2p1"

SPLIT_SIZES = {
    "sft_train": 400,
    "sft_val": 100,
    "pref_train": 300,
    "pref_val": 200,
}


@dataclass(frozen=True)
class Example:
    expr: str               # e.g. "47+5"
    prompt: tuple[int, ...]  # (BOS, 4, 7, PLUS, 5, SEP)
    answer: tuple[int, ...]  # (0, 5, 2)


@dataclass(frozen=True)
class PreferencePair:
    expr: str
    prompt: tuple[int, ...]
    chosen: tuple[int, ...]    # correct answer
    rejected: tuple[int, ...]  # off-by-one answer


@dataclass(frozen=True)
class Splits:
    sft_train: tuple[Example, ...]
    sft_val: tuple[Example, ...]
    pref_train: tuple[PreferencePair, ...]
    pref_val: tuple[PreferencePair, ...]


def _digits3(n: int) -> tuple[int, int, int]:
    return n // 100, (n // 10) % 10, n % 10


def make_example(a: int, b: int, c: int) -> Example:
    result = 10 * a + b + c
    return Example(expr=f"{a}{b}+{c}",
                   prompt=(BOS, a, b, PLUS, c, SEP),
                   answer=_digits3(result))


def make_pair(a: int, b: int, c: int) -> PreferencePair:
    ex = make_example(a, b, c)
    result = 10 * a + b + c
    wrong = result - 1 if result > 0 else result + 1
    return PreferencePair(expr=ex.expr, prompt=ex.prompt,
                          chosen=ex.answer, rejected=_digits3(wrong))


def all_problems() -> list[tuple[int, int, int]]:
    """All 1000 (a, b, c) problems in lexicographic order."""
    return [(a, b, c) for a in range(10) for b in range(10) for c in range(10)]


def make_splits(seed: int = 0) -> Splits:
    """Deterministically shuffle all 1000 problems and slice into disjoint splits."""
    problems = all_problems()
    random.Random(seed).shuffle(problems)
    n1 = SPLIT_SIZES["sft_train"]
    n2 = n1 + SPLIT_SIZES["sft_val"]
    n3 = n2 + SPLIT_SIZES["pref_train"]
    sft_train = tuple(make_example(*p) for p in problems[:n1])
    sft_val = tuple(make_example(*p) for p in problems[n1:n2])
    pref_train = tuple(make_pair(*p) for p in problems[n2:n3])
    pref_val = tuple(make_pair(*p) for p in problems[n3:])
    return Splits(sft_train=sft_train, sft_val=sft_val,
                  pref_train=pref_train, pref_val=pref_val)


def verifiable_reward(completions, answers, format_bonus: float = 0.1):
    """Rule reward for GRPO (PyTorch tensors, any device).

    completions, answers: (N, 3) long tensors.
    reward = 1.0 * exact_match + format_bonus * all_tokens_are_digits.
    This is a toy analogue of DeepSeek-R1's correctness + format rewards:
    objective, cheap, and not hackable beyond actually solving the task
    (the format bonus only rewards emitting valid digit tokens).
    """
    exact = (completions == answers).all(dim=1).float()
    is_digit = ((completions >= 0) & (completions <= 9)).all(dim=1).float()
    return exact + format_bonus * is_digit


def decode_completion(token_ids) -> str:
    """Human-readable completion for logs: digits stay digits, specials as names."""
    names = {BOS: "<bos>", SEP: "<sep>", PLUS: "+"}
    return "".join(names.get(int(t), str(int(t))) for t in token_ids)
