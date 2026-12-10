#!/usr/bin/env python3
"""Validated automated error-mode taxonomy for math reasoning test outputs."""

import ast
import json
import math
import operator as op
import re
from collections import Counter
from pathlib import Path

RESULTS_ROOT = Path("results/pyreft_ablation_e3")

RUN_PATTERNS = {
    "Zero-Shot": "zero_shot/zero_shot.seed42",
    "LoRA": "lora/lora.r32.a64.seed42",
    "LoReFT-Block": "*block*",
    "LoReFT-Attn": "*attn*",
    "LoReFT-MLP": "*mlp*",
}

DATASETS = ["gsm8k", "SVAMP", "mawps", "AQuA"]

SAFE_OPS = {
    ast.Add: op.add,
    ast.Sub: op.sub,
    ast.Mult: op.mul,
    ast.Div: op.truediv,
    ast.USub: op.neg,
}


def safe_eval(expr: str):
    """Safely evaluate basic arithmetic expressions including 'x' as multiply."""
    try:
        # Convert standalone 'x' between numbers/parens into '*'
        expr = re.sub(r"(?<=[0-9\)])\s*[xX×]\s*(?=[0-9\(\-])", "*", expr)
        expr = expr.replace(",", "").replace("÷", "/").replace("$", "").strip()
        if not re.fullmatch(r"[0-9\.\+\-\*\/\(\)\s]+", expr):
            return None
        node = ast.parse(expr, mode="eval").body

        def _eval(n):
            if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
                return float(n.value)
            if isinstance(n, ast.UnaryOp) and type(n.op) in SAFE_OPS:
                return SAFE_OPS[type(n.op)](_eval(n.operand))
            if isinstance(n, ast.BinOp) and type(n.op) in SAFE_OPS:
                denom = _eval(n.right)
                if isinstance(n.op, ast.Div) and denom == 0:
                    return None
                return SAFE_OPS[type(n.op)](_eval(n.left), denom)
            return None

        return _eval(node)
    except Exception:
        return None


def is_correct(item: dict, dataset: str) -> bool:
    pred = item.get("generation")
    gold = str(item.get("answer", "")).strip()
    if pred is None or str(pred).strip() == "":
        return False
    pred_s = str(pred).strip()
    if dataset == "AQuA":
        return pred_s.upper() == gold.upper()
    try:
        return abs(float(pred_s.replace(",", "")) - float(gold.replace(",", ""))) <= 0.001
    except (TypeError, ValueError):
        return False


def has_arithmetic_error(raw_gen: str) -> bool:
    """Check explicit equations like '20 x 0.70 = 14' or '20 - 54 = 6'."""
    # Require an actual operator in LHS so we never match 'x = 200' or '10 = 200'
    matches = re.findall(
        r"(?<![A-Za-z0-9_])(\$?[0-9][0-9\.,\$\s\+\-\*\/×÷xX\(\)]*[0-9\)])\s*=\s*(-?\$?[0-9][0-9\.,]*)",
        raw_gen,
    )
    for lhs, rhs in matches:
        if not re.search(r"[\+\-\*\/×÷]|(?<=[0-9\)])\s*[xX]\s*(?=[0-9\(\-])", lhs):
            continue
        lhs_val = safe_eval(lhs)
        rhs_val = safe_eval(rhs)
        if lhs_val is not None and rhs_val is not None:
            if not math.isclose(lhs_val, rhs_val, rel_tol=1e-3, abs_tol=1e-2):
                return True
    return False


def is_repetition_or_truncated(raw_gen: str) -> bool:
    lines = [ln.strip() for ln in raw_gen.splitlines() if ln.strip()]
    if len(lines) >= 4 and len(set(lines[-4:])) == 1:
        return True
    return False


def classify_item(item: dict, dataset: str) -> str:
    if is_correct(item, dataset):
        return "correct"

    raw_gen = str(item.get("raw_generation", ""))
    pred = item.get("generation")
    gold = str(item.get("answer", "")).strip()

    # 1. Extraction / Truncation (checked first, including repetition loops)
    if pred is None or str(pred).strip() == "" or is_repetition_or_truncated(raw_gen):
        return "Extraction / Truncation"
    if dataset == "AQuA":
        stated_opt = re.search(
            r"(?:answer is|option)\s*\(?([A-E])\)?", raw_gen, re.IGNORECASE
        )
        if stated_opt and stated_opt.group(1).upper() == gold.upper():
            return "Extraction / Truncation"

    # 2. Arithmetic Execution
    if has_arithmetic_error(raw_gen):
        return "Arithmetic Execution"

    # 3. Option Alignment (AQuA): gold option value appears in the FINAL sentence
    if dataset == "AQuA":
        instruction = str(item.get("instruction", ""))
        opt_match = re.search(rf"\({re.escape(gold)}\)\s*([^\n]+?)(?=\s*\([A-E]\)|$)", instruction)
        last_line = raw_gen.strip().splitlines()[-1] if raw_gen.strip() else ""
        if opt_match:
            opt_val = opt_match.group(1).strip().lower()
            if len(opt_val) >= 2 and re.search(rf"\b{re.escape(opt_val)}\b", last_line.lower()):
                return "Option Alignment"

    # 4. Operand Routing / Setup
    return "Operand Routing / Setup"


def find_run_dir(pattern: str):
    for m in sorted(RESULTS_ROOT.glob(pattern)):
        if m.is_dir() and (m / "eval_results.json").is_file():
            return m
    return None


def main():
    categories = [
        "Operand Routing / Setup",
        "Arithmetic Execution",
        "Option Alignment",
        "Extraction / Truncation",
    ]
    for label, pattern in RUN_PATTERNS.items():
        run_dir = find_run_dir(pattern)
        if not run_dir:
            print(f"[{label}] Waiting for eval_results.json...\n")
            continue

        print(f"=== {label} ({run_dir.name}) ===")
        for ds in DATASETS:
            out_file = run_dir / f"{ds}_test_outputs.json"
            if not out_file.is_file():
                continue
            items = json.loads(out_file.read_text(encoding="utf-8"))
            counts = Counter(classify_item(x, ds) for x in items)
            total_err = sum(v for k, v in counts.items() if k != "correct")
            breakdown = ", ".join(
                f"{k}: {counts[k]} ({100 * counts[k] / max(total_err, 1):.1f}%)"
                for k in categories
                if counts[k] > 0
            )
            print(f"  {ds:6s} | Errors: {total_err:4d}/{len(items):4d} | {breakdown}")
        print()


if __name__ == "__main__":
    main()