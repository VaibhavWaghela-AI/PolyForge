"""
format_hunyuan_dataset.py - Convert master prompt list into Hunyuan training JSONL.

Reads data/master_prompt_list.txt (one prompt per line), extracts a short
"lazy prompt" as the instruction, and writes paired
{"instruction": ..., "output": ...} records to
data/hunyuan_training_data.jsonl.

Usage:
    python -m data.format_hunyuan_dataset
    # or
    python data/format_hunyuan_dataset.py
"""

import json
import os
import re

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
INPUT_FILE = os.path.join(_THIS_DIR, "master_prompt_list.txt")
OUTPUT_FILE = os.path.join(_THIS_DIR, "hunyuan_training_data.jsonl")

# ---------------------------------------------------------------------------
# Split keywords used to truncate the full prompt into a lazy instruction
# ---------------------------------------------------------------------------
SPLIT_KEYWORDS: list[str] = [
    " with ",
    " on ",
    " in ",
    " featuring ",
    " filled with ",
    " surrounded by ",
    " covered in ",
    " containing ",
    " and ",
]


def extract_lazy_prompt(full_prompt: str) -> str:
    """Return a short 'lazy' version of *full_prompt*.

    Finds the first occurrence of any split keyword and keeps only the
    text before it.  If no keyword is found, returns the first 3-4 words.
    """
    earliest_pos = len(full_prompt)
    for kw in SPLIT_KEYWORDS:
        pos = full_prompt.lower().find(kw.lower())
        if pos != -1 and pos < earliest_pos:
            earliest_pos = pos

    if earliest_pos < len(full_prompt):
        return full_prompt[:earliest_pos].strip()

    # Fallback: first 4 words
    words = full_prompt.split()
    return " ".join(words[:4]).strip()


def _clean_line(line: str) -> str:
    """Strip leading numbers, bullets, dashes, or dots from a line."""
    return re.sub(r"^\s*[\d\.\-\*\)]+\s*", "", line).strip()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    if not os.path.exists(INPUT_FILE):
        print(f"[ERROR] Input file not found: {INPUT_FILE}")
        print("        Run  python -m data.generate_prompts  first.")
        raise SystemExit(1)

    count = 0
    with open(INPUT_FILE, "r", encoding="utf-8") as fin, \
         open(OUTPUT_FILE, "w", encoding="utf-8") as fout:

        for raw_line in fin:
            cleaned = _clean_line(raw_line)
            if not cleaned:
                continue

            instruction = extract_lazy_prompt(cleaned)
            record = {"instruction": instruction, "output": cleaned}
            fout.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1

    print(f"Done! Wrote {count} rows to {OUTPUT_FILE}")
