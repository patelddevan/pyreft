#!/usr/bin/env python3
"""Exact two-sided paired McNemar's tests (pure Python, no scipy)."""

import json
import math
from pathlib import Path

BASE = Path("results/pyreft_ablation_e3")

RUNS = {
    "LoRA":         "lora.r32.a64.seed42",
    "LoReFT-Block": "Llama-3.2-3B.math.block.r8.s42",
    "LoReFT-Attn":  "Llama-3.2-3B.math.attn.r8.s42",
    "LoReFT-MLP":   "Llama-3.2-3B.math.mlp.r8.s42",
}

BENCHMARKS = ["gsm8k", "SVAMP", "mawps", "AQuA"]

PAIRS = [
    ("LoReFT-MLP",  "LoReFT-Block"),
    ("LoReFT-Attn", "LoReFT-Block"),
    ("LoReFT-MLP",  "LoReFT-Attn"),
    ("LoRA",        "LoReFT-Block"),
    ("LoRA",        "LoReFT-Attn"),
    ("LoRA",        "LoReFT-MLP"),
]


def find_run_dir(run_name: str) -> Path:
    matches = [p for p in sorted(BASE.rglob(run_name)) if p.is_dir()]
    if not matches:
        raise FileNotFoundError(f"Could not find run directory '{run_name}' under {BASE}")
    return matches[0]


def is_item_correct(item: dict, bench: str) -> bool:
    gen = item.get("generation")
    ans = item.get("answer")
    if gen is None or ans is None:
        return False
    gen_s = str(gen).strip()
    ans_s = str(ans).strip()
    if not gen_s:
        return False
    if bench.lower() == "aqua":
        return gen_s.upper() == ans_s.upper()
    try:
        return abs(float(gen_s.replace(",", "")) - float(ans_s.replace(",", ""))) <= 0.001
    except ValueError:
        return False


def load_correct(run_dir: str, bench: str) -> list[bool]:
    d = find_run_dir(run_dir)
    candidates = [
        p for p in sorted(d.rglob("*.json"))
        if bench.lower() in p.name.lower() and "eval_results" not in p.name.lower()
    ]
    if not candidates:
        existing = [p.name for p in sorted(d.rglob("*.json"))]
        raise FileNotFoundError(f"No {bench} output file in {d}. Found: {existing}")
    with open(candidates[0]) as f:
        data = json.load(f)
    if isinstance(data, dict):
        data = data.get("outputs", data.get("results", list(data.values())))
    return [is_item_correct(item, bench) for item in data]


def binom_two_sided_p(k: int, n: int) -> float:
    """Exact two-sided p-value for Bin(n, 0.5) <= k without float overflow."""
    if n == 0:
        return 1.0
    s = sum(math.comb(n, i) for i in range(k + 1))
    shift = max(0, s.bit_length() - 53)
    p_one_sided = math.ldexp(s >> shift, shift - n)
    return min(1.0, 2.0 * p_one_sided)


def mcnemar_exact(a: list[bool], b: list[bool]):
    assert len(a) == len(b), f"Length mismatch: {len(a)} vs {len(b)}"
    n10 = sum(x and not y for x, y in zip(a, b))  # A right, B wrong
    n01 = sum(not x and y for x, y in zip(a, b))  # A wrong, B right
    pval = binom_two_sided_p(min(n10, n01), n10 + n01)
    diff_pp = 100.0 * (sum(a) - sum(b)) / len(a)
    return n10, n01, diff_pp, pval


def holm_bonferroni(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, pvals[idx] * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj


def main():
    vec = {
        name: {b: load_correct(rdir, b) for b in BENCHMARKS}
        for name, rdir in RUNS.items()
    }
    for name in RUNS:
        vec[name]["ALL"] = [x for b in BENCHMARKS for x in vec[name][b]]

    # Sanity check against Table 1 accuracies
    print("=== Sanity Check (Computed Accuracies %) ===")
    for name in RUNS:
        accs = " | ".join(f"{b}: {100*sum(vec[name][b])/len(vec[name][b]):5.2f}" for b in BENCHMARKS)
        print(f"  {name:13s} -> {accs}")
    print()

    rows = []
    for a_name, b_name in PAIRS:
        for b in BENCHMARKS + ["ALL"]:
            n10, n01, diff_pp, p = mcnemar_exact(vec[a_name][b], vec[b_name][b])
            rows.append((f"{a_name} vs {b_name}", b, n10, n01, diff_pp, p))

    adj_ps = holm_bonferroni([r[5] for r in rows])

    print(f"{'Comparison':28s} | {'Bench':6s} | {'A>B':>4s} {'B>A':>4s} | {'Diff':>8s} | {'p-raw':>8s} | {'p-Holm':>8s}")
    print("-" * 86)
    for idx, (comp, b, n10, n01, diff_pp, p) in enumerate(rows):
        p_h = adj_ps[idx]
        sig = "**" if p_h < 0.01 else ("*" if p_h < 0.05 else "")
        print(f"{comp:28s} | {b:6s} | {n10:4d} {n01:4d} | {diff_pp:+7.2f}% | {p:8.4f} | {p_h:8.4f} {sig}")
        if b == "ALL":
            print("-" * 86)


if __name__ == "__main__":
    main()