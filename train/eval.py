#!/usr/bin/env python3
"""
Laura eval: score a model on tool calling, save results, plot comparisons.

Usage (run from the project folder):
  python train/eval.py run  --model Qwen/Qwen2.5-1.5B-Instruct --system full  --label base-full
  python train/eval.py run  --model Qwen/Qwen2.5-1.5B-Instruct --system short --label base-short
  # after fine-tuning (path to the LoRA adapter folder, or a merged model):
  python train/eval.py run  --model train/out/laura-lora --system short --label finetuned
  python train/eval.py plot results/base-full.json results/base-short.json results/finetuned.json

Optional: --test data/test.jsonl uses your own test set instead of the built-in prompts.
Use --system data to use the system prompt stored in each test example (jsonl only).
"""
import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

DEFAULT_MODEL = "qwen/qwen2.5-1.5b-instruct"

SYSTEM_FULL = """You are Laura, a local assistant. If the user wants an action, reply with ONLY one line of JSON in one of these formats:
{"tool": "set_reminder", "text": string, "time": string|null}
{"tool": "set_timer", "seconds": integer, "label": string|null}
{"tool": "add_note", "text": string}
{"tool": "search_notes", "query": string}
{"tool": "open_app", "app": string}
{"tool": "calculate", "expression": string}
{"tool": "set_volume", "action": "set"|"up"|"down"|"mute"|"unmute", "level": integer|null}
{"tool": "take_screenshot", "target": "full"|"window"|"region"}
Otherwise reply with normal text.
Current time: 2026-11-25T14:30"""

SYSTEM_SHORT = "You are Laura, a local assistant."

# (prompt, expected tool, or None if it should be a plain text reply)
TESTS = [
    # set_reminder
    ("remind me to call mom at 6", "set_reminder"),
    ("uhh set smth for like 5ish tmrw to finish bio hw", "set_reminder"),
    ("reminder: dentist friday 3pm", "set_reminder"),
    ("remind me to submit the essay tomorrow at 5pm", "set_reminder"),
    # set_timer
    ("timer 20 min for pasta", "set_timer"),
    ("set a timer for 90 seconds", "set_timer"),
    ("tmier 5 min", "set_timer"),
    ("countdown 10 minutes for the oven", "set_timer"),
    # add_note
    ("note: buy milk and charger", "add_note"),
    ("write down that the wifi password is on the fridge", "add_note"),
    ("save a note - project due thursday", "add_note"),
    ("jot down: ask teacher about extra credit", "add_note"),
    # search_notes
    ("what did i write about milk", "search_notes"),
    ("find my notes about the project", "search_notes"),
    ("do i have any notes on wifi", "search_notes"),
    ("show my notes", "search_notes"),
    # open_app
    ("pull up spotify pls", "open_app"),
    ("open firefox", "open_app"),
    ("launch the terminal", "open_app"),
    ("start discord", "open_app"),
    # calculate
    ("whats 15% of 84", "calculate"),
    ("calculate 23 * 47", "calculate"),
    ("how much is 1250 divided by 5", "calculate"),
    ("what's 18% tip on 64", "calculate"),
    # set_volume
    ("turn it down a bit", "set_volume"),
    ("set volume to 30", "set_volume"),
    ("mute", "set_volume"),
    ("make it louder", "set_volume"),
    # take_screenshot
    ("screenshot my screen", "take_screenshot"),
    ("take a screenshot of this window", "take_screenshot"),
    ("capture a region of the screen", "take_screenshot"),
    ("ss pls", "take_screenshot"),
    # plain chat, including near-misses that must NOT trigger a tool
    ("what's a timer?", None),
    ("how do i take a screenshot on linux", None),
    ("explain what a reminder app does", None),
    ("how do i open a terminal on linux?", None),
    ("what does mute mean", None),
    ("hey how are you", None),
    ("what's the capital of france", None),
    ("tell me a joke", None),
    ("can you explain percentages?", None),
    ("who wrote hamlet", None),
]

# ---------- strict validation (mirrors SCHEMAS.md / the future zod schemas) ----------

FIELDS = {
    "set_reminder": {"text", "time"},
    "set_timer": {"seconds", "label"},
    "add_note": {"text"},
    "search_notes": {"query"},
    "open_app": {"app"},
    "calculate": {"expression"},
    "set_volume": {"action", "level"},
    "take_screenshot": {"target"},
}


def _is_int(x):
    return isinstance(x, int) and not isinstance(x, bool)


def validate(d):
    """True only if d is a dict that exactly matches one tool schema."""
    if not isinstance(d, dict):
        return False
    t = d.get("tool")
    if t not in FIELDS or set(d) != FIELDS[t] | {"tool"}:
        return False
    if t == "set_reminder":
        if not isinstance(d["text"], str):
            return False
        return d["time"] is None or (
            isinstance(d["time"], str)
            and re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d", d["time"]) is not None
        )
    if t == "set_timer":
        return (
            _is_int(d["seconds"])
            and d["seconds"] > 0
            and (d["label"] is None or isinstance(d["label"], str))
        )
    if t == "add_note":
        return isinstance(d["text"], str)
    if t == "search_notes":
        return isinstance(d["query"], str)
    if t == "open_app":
        return isinstance(d["app"], str) and d["app"] != "" and d["app"] == d["app"].lower()
    if t == "calculate":
        return (
            isinstance(d["expression"], str)
            and re.fullmatch(r"[0-9+\-*/(). ]+", d["expression"]) is not None
        )
    if t == "set_volume":
        if d["action"] not in ("set", "up", "down", "mute", "unmute"):
            return False
        if d["action"] == "set":
            return _is_int(d["level"]) and 0 <= d["level"] <= 100
        return d["level"] is None
    if t == "take_screenshot":
        return d["target"] in ("full", "window", "region")
    return False


def parse(reply):
    """Strict: the whole reply must be clean JSON (no code fences, no extra text)."""
    try:
        return json.loads(reply.strip())
    except Exception:
        return None


# ---------- loading tests ----------

def load_tests(path):
    items = []
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            msgs = json.loads(line)["messages"]
            system = next((m["content"] for m in msgs if m["role"] == "system"), None)
            user = [m["content"] for m in msgs if m["role"] == "user"][-1]
            answer = [m["content"] for m in msgs if m["role"] == "assistant"][-1]
            exp = parse(answer)
            if isinstance(exp, dict) and "tool" in exp:
                items.append({"prompt": user, "tool": exp["tool"], "dict": exp, "system": system})
            else:
                items.append({"prompt": user, "tool": None, "dict": None, "system": system})
    return items


def builtin_tests():
    return [{"prompt": p, "tool": t, "dict": None, "system": None} for p, t in TESTS]


# ---------- model ----------

def load_model(path):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32

    if os.path.exists(os.path.join(path, "adapter_config.json")):
        from peft import PeftConfig, PeftModel

        base_name = PeftConfig.from_pretrained(path).base_model_name_or_path
        tok = AutoTokenizer.from_pretrained(base_name)
        model = AutoModelForCausalLM.from_pretrained(base_name, dtype=dtype)
        model = PeftModel.from_pretrained(model, path)
    else:
        tok = AutoTokenizer.from_pretrained(path)
        model = AutoModelForCausalLM.from_pretrained(path, dtype=dtype)

    model.to(device)
    model.eval()
    return tok, model


def generate(tok, model, system, prompt):
    import torch

    messages = [{"role": "system", "content": system}, {"role": "user", "content": prompt}]
    inputs = tok.apply_chat_template(
        messages, add_generation_prompt=True, return_tensors="pt", return_dict=True
    ).to(model.device)
    with torch.no_grad():
        out = model.generate(
            **inputs, max_new_tokens=100, do_sample=False, pad_token_id=tok.eos_token_id
        )
    return tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()


# ---------- run ----------

def pct(n, d):
    return round(100 * n / d, 1) if d else None


def run(args):
    if args.test:
        tests = load_tests(args.test)
    else:
        tests = builtin_tests()
    if args.system == "data" and not args.test:
        sys.exit("--system data needs --test data/test.jsonl")

    tok, model = load_model(args.model)
    results = []
    start = time.time()

    for i, t in enumerate(tests, 1):
        if args.system == "full":
            system = SYSTEM_FULL
        elif args.system == "short":
            system = SYSTEM_SHORT
        else:
            system = t["system"]

        reply = generate(tok, model, system, t["prompt"])
        d = parse(reply)
        r = {"prompt": t["prompt"], "expected_tool": t["tool"], "reply": reply}

        if t["tool"]:
            r["valid"] = validate(d)
            r["got_tool"] = d.get("tool") if isinstance(d, dict) else None
            r["passed"] = bool(r["valid"] and d["tool"] == t["tool"])
            r["exact"] = (d == t["dict"]) if t["dict"] is not None else None
        else:
            r["passed"] = reply != "" and '"tool"' not in reply
        results.append(r)

        mark = "✓" if r["passed"] else "✗"
        print(f"[{i}/{len(tests)}] {mark} {t['prompt']!r}")
        if not r["passed"]:
            print(f"      expected={t['tool']}  got={r.get('got_tool')}  raw: {reply[:100]!r}")

    tool_items = [r for r in results if r["expected_tool"]]
    chat_items = [r for r in results if not r["expected_tool"]]
    exact_items = [r for r in tool_items if r.get("exact") is not None]

    metrics = {
        "Valid format": pct(sum(r["valid"] for r in tool_items), len(tool_items)),
        "Right tool": pct(sum(r["passed"] for r in tool_items), len(tool_items)),
        "Chat OK": pct(sum(r["passed"] for r in chat_items), len(chat_items)),
        "Overall": pct(sum(r["passed"] for r in results), len(results)),
        "Exact match": pct(sum(r["exact"] for r in exact_items), len(exact_items)),
    }

    out = {
        "label": args.label,
        "model": args.model,
        "system": args.system,
        "n": len(results),
        "seconds": round(time.time() - start),
        "metrics": metrics,
        "items": results,
    }
    Path(args.out).mkdir(exist_ok=True)
    path = Path(args.out) / f"{args.label}.json"
    path.write_text(json.dumps(out, indent=2, ensure_ascii=False))

    print(f"\n=== {args.label} ({len(results)} prompts) ===")
    for k, v in metrics.items():
        if v is not None:
            print(f"{k:>14}: {v}%")
    print(f"\nSaved to {path}")


# ---------- plot ----------

def plot(args):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    runs = [json.loads(Path(p).read_text()) for p in args.files]
    names = ["Valid format", "Right tool", "Chat OK", "Overall", "Exact match"]
    names = [n for n in names if all(r["metrics"].get(n) is not None for r in runs)]

    width = 0.8 / len(runs)
    fig, ax = plt.subplots(figsize=(10, 5))
    for i, r in enumerate(runs):
        xs = [j + i * width for j in range(len(names))]
        vals = [r["metrics"][n] for n in names]
        bars = ax.bar(xs, vals, width, label=r["label"])
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 1, f"{v:.0f}", ha="center", fontsize=9)

    ax.set_xticks([j + width * (len(runs) - 1) / 2 for j in range(len(names))])
    ax.set_xticklabels(names)
    ax.set_ylim(0, 110)
    ax.set_ylabel("% of test prompts")
    ax.set_title("Laura: tool-calling accuracy")
    ax.legend()
    plt.tight_layout()
    plt.savefig(args.out, dpi=150)
    print(f"Saved graph to {args.out}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="score a model")
    r.add_argument("--model", default=DEFAULT_MODEL)
    r.add_argument("--system", choices=["full", "short", "data"], default="full")
    r.add_argument("--label", required=True)
    r.add_argument("--test", help="path to test.jsonl (default: built-in prompts)")
    r.add_argument("--out", default="results")
    r.set_defaults(func=run)

    g = sub.add_parser("plot", help="compare saved results")
    g.add_argument("files", nargs="+")
    g.add_argument("--out", default="results/comparison.png")
    g.set_defaults(func=plot)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
