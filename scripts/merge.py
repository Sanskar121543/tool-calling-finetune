"""Fold a LoRA adapter into the base weights, for serving.

    python scripts/merge.py --adapter models/lora --out models/merged
"""
import argparse

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM

from toolcall import runtime
from toolcall.prompting import BASE_MODEL, BASE_REVISION

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    base = AutoModelForCausalLM.from_pretrained(BASE_MODEL, revision=BASE_REVISION, dtype=torch.float32)
    merged = PeftModel.from_pretrained(base, args.adapter).merge_and_unload()
    merged.to(torch.bfloat16).save_pretrained(args.out)
    runtime.load_tokenizer().save_pretrained(args.out)
    print(f"saved {args.out}")
