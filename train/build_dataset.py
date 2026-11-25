#!/usr/bin/env python3
"""
Build data/train.jsonl and data/test.jsonl from the raw chatbot output.

Put the generated files in data/raw/*.txt (lines like: USER ||| REPLY), then run
from the project folder:
    python train/build_dataset.py

Bad lines are skipped and listed. The system prompt is added automatically
(it comes from eval.py, so training and evaluation always match).
"""
import json
import random
import sys
from collections import Counter
from pathlib import Path

from eval import SYSTEM_FULL, validate

RAW = Path("data/raw")
OUT = Path("data")
TEST_FRACTION = 0.10
SEED = 42


def main():
    files = sorted(RAW.glob("*.txt"))
    if not files:
        sys.exit("No files found in data/raw/*.txt")

    seen = set()
    examples = []
    skipped = []

    for f in files:
        for n, line in enumerate(f.read_text(encoding="utf-8").splitlines(), 1):
            line = line.strip()
            if not line:
                continue
            where = f"{f.name}:{n}"

            if " ||| " not in line:
                skipped.append((where, "no ' ||| ' separator", line[:60]))
                continue
            user, assistant = [s.strip() for s in line.split(" ||| ", 1)]
            if not user or not assistant:
                skipped.append((where, "empty side", line[:60]))
                continue
            if user.lower() in seen:
                skipped.append((where, "duplicate user message", line[:60]))
                continue

            if assistant.startswith("{"):
                try:
                    d = json.loads(assistant)
                except Exception:
                    skipped.append((where, "invalid JSON", line[:60]))
                    continue
                if not validate(d):
                    skipped.append((where, "does not match a tool schema", line[:60]))
                    continue
                assistant = json.dumps(d, ensure_ascii=False)  # consistent spacing
                kind = d["tool"]
            else:
                if '"tool"' in assistant:
                    skipped.append((where, "chat reply contains a tool call", line[:60]))
                    continue
                kind = "chat"

            seen.add(user.lower())
            examples.append({"user": user, "assistant": assistant, "kind": kind})

    random.Random(SEED).shuffle(examples)
    n_test = max(1, round(len(examples) * TEST_FRACTION))
    test, train = examples[:n_test], examples[n_test:]

    def write(path, rows):
        with open(path, "w", encoding="utf-8") as out:
            for r in rows:
                msgs = [
                    {"role": "system", "content": SYSTEM_FULL},
                    {"role": "user", "content": r["user"]},
                    {"role": "assistant", "content": r["assistant"]},
                ]
                out.write(json.dumps({"messages": msgs}, ensure_ascii=False) + "\n")

    OUT.mkdir(exist_ok=True)
    write(OUT / "train.jsonl", train)
    write(OUT / "test.jsonl", test)

    print(f"Read {len(files)} files -> kept {len(examples)}, skipped {len(skipped)}")
    print(f"train.jsonl: {len(train)}   test.jsonl: {len(test)}\n")
    counts = Counter(e["kind"] for e in examples)
    for kind, c in sorted(counts.items()):
        flag = "   <- low, generate more" if c < 40 else ""
        print(f"{kind:>16}: {c}{flag}")

    if skipped:
        print("\nSkipped lines (first 20):")
        for where, why, text in skipped[:20]:
            print(f"  {where}  [{why}]  {text}")


if __name__ == "__main__":
    main()
