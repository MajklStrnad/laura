#!/usr/bin/env python3
"""
LoRA fine-tune Qwen2.5-1.5B-Instruct on train.jsonl (made by build_dataset.py).

Usage:  python train_lora.py [path/to/train.jsonl]
Output: ./laura-lora  (the LoRA adapter) and laura-lora.zip
"""
import json
import shutil
import sys

import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
TRAIN = sys.argv[1] if len(sys.argv) > 1 else "train.jsonl"
OUT = "laura-lora"


def load_dataset(path):
    """Split each example into prompt (system + user) and completion (assistant).
    The model is then trained ONLY on the assistant's answer."""
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            msgs = json.loads(line)["messages"]
            rows.append({"prompt": msgs[:-1], "completion": [msgs[-1]]})
    return Dataset.from_list(rows)


def main():
    if not torch.cuda.is_available():
        print("WARNING: no GPU found. In Colab: Runtime -> Change runtime type -> T4 GPU")

    dataset = load_dataset(TRAIN)
    print(f"Loaded {len(dataset)} training examples")

    tok = AutoTokenizer.from_pretrained(MODEL)
    # float32 weights + fp16 autocast: the safe combination on a T4 GPU
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32)

    lora = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules="all-linear",
        task_type="CAUSAL_LM",
    )

    config = SFTConfig(
        output_dir="checkpoints",
        num_train_epochs=2,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=4,  # effective batch size 16
        learning_rate=2e-4,
        lr_scheduler_type="cosine",
        warmup_steps=10,
        logging_steps=10,
        save_strategy="no",
        fp16=True,
        max_length=512,
        completion_only_loss=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        report_to="none",
    )

    trainer = SFTTrainer(
        model=model,
        args=config,
        train_dataset=dataset,
        processing_class=tok,
        peft_config=lora,
    )
    trainer.train()

    trainer.save_model(OUT)
    tok.save_pretrained(OUT)
    shutil.make_archive(OUT, "zip", OUT)
    print(f"\nDone. Adapter saved to ./{OUT} and ./{OUT}.zip")


if __name__ == "__main__":
    main()
