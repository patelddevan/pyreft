#!/usr/bin/env python3
"""Sample categorized errors from completed LoReFT runs for audit."""

import json
import random
from collections import defaultdict
from pathlib import Path
from analyze_errors import DATASETS, RUN_PATTERNS, classify_item, find_run_dir

random.seed(42)
TARGET_MODELS = ["LoReFT-Block", "LoReFT-Attn", "LoReFT-MLP"]
SAMPLES_PER_CATEGORY = 8
OUT_FILE = Path("error_audit_sample.txt")

buckets = defaultdict(list)

for label in TARGET_MODELS:
    run_dir = find_run_dir(RUN_PATTERNS[label])
    if not run_dir:
        continue
    for ds in DATASETS:
        out_file = run_dir / f"{ds}_test_outputs.json"
        if not out_file.is_file():
            continue
        for idx, item in enumerate(json.loads(out_file.read_text(encoding="utf-8"))):
            cat = classify_item(item, ds)
            if cat != "correct":
                buckets[cat].append((label, ds, idx, item))

lines = []
sample_id = 1
for cat in [
    "Operand Routing / Setup",
    "Arithmetic Execution",
    "Option Alignment",
    "Extraction / Truncation",
]:
    pool = buckets[cat]
    chosen = random.sample(pool, min(SAMPLES_PER_CATEGORY, len(pool)))
    for label, ds, idx, item in chosen:
        lines.append(
            f"=== SAMPLE {sample_id} | {label} | {ds} #{idx} ===\n"
            f"SCRIPT_LABEL: {cat}\n"
            f"GOLD: {item.get('answer')} | EXTRACTED: {item.get('generation')}\n"
            f"INSTRUCTION: {item.get('instruction')}\n"
            f"RAW_GENERATION:\n{item.get('raw_generation')}\n"
        )
        sample_id += 1

OUT_FILE.write_text("\n".join(lines), encoding="utf-8")
print(f"Wrote {sample_id - 1} samples to {OUT_FILE}")