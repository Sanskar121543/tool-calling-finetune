"""Does 4-bit rounding change whether the model calls a tool?

Following Wu et al. (arXiv 2608.06564), the margin is the logit of the call token
minus the logit of the text-opening token "I", at the first generated position.
A flip is a change of sign between full precision and the quantized model.

    python scripts/call_decision.py --name base
    python scripts/call_decision.py --name lora --model models/merged
"""
import argparse
import gc
import json

import torch
from transformers import AutoModelForCausalLM

from toolcall import runtime
from toolcall.prompting import render_prompt
from toolcall.quantize import quantize_decoder


def margins(model, tokenizer, records):
    call = tokenizer.convert_tokens_to_ids("<tool_call>")
    text = tokenizer("I", add_special_tokens=False)["input_ids"][0]
    values = []
    for record in records:
        ids = tokenizer(render_prompt(tokenizer, record), return_tensors="pt",
                        add_special_tokens=False).to(model.device)
        with torch.inference_mode():
            logits = model(**ids, logits_to_keep=1).logits[0, -1].float()
        values.append((logits[call] - logits[text]).item())
    return values


def flip_rate(full, quantized, rows):
    readable = [i for i in rows if full[i] != 0]
    flips = sum((full[i] > 0) != (quantized[i] > 0) for i in readable)
    return {"flips": flips, "items": len(readable), "percent": round(100 * flips / len(readable), 1)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--model", help="local merged model; base model if omitted")
    args = parser.parse_args()

    tokenizer = runtime.load_tokenizer()
    path = runtime.ROOT / "data" / "test" / "call_decision.jsonl"
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    should_call = [i for i, r in enumerate(records) if r["should_call"]]
    should_reply = [i for i, r in enumerate(records) if not r["should_call"]]

    def load(quantize=None):
        if args.model:
            options = {"dtype": torch.bfloat16, "device_map": "cuda"}
            if quantize == "nf4":
                from transformers import BitsAndBytesConfig
                options["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True, bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
            return AutoModelForCausalLM.from_pretrained(args.model, **options).eval()
        return runtime.load_model(quantize).eval()

    variants = {}
    for variant in ["full", "rtn4", "nf4"]:
        model = load("nf4" if variant == "nf4" else None)
        if variant == "rtn4":
            print(f"rounded {quantize_decoder(model)} linear layers")
        variants[variant] = margins(model, tokenizer, records)
        del model
        gc.collect()
        torch.cuda.empty_cache()

    full = variants["full"]
    report = {"name": args.name, "model": args.model, "environment": runtime.environment(), "results": {}}
    for variant, values in variants.items():
        entry = {
            "calls_on_call_items": sum(values[i] > 0 for i in should_call),
            "calls_on_reply_items": sum(values[i] > 0 for i in should_reply),
            "call_items": len(should_call), "reply_items": len(should_reply),
        }
        if variant != "full":
            entry["flip_call_items"] = flip_rate(full, values, should_call)
            entry["flip_reply_items"] = flip_rate(full, values, should_reply)
        report["results"][variant] = entry
    report["margins"] = {records[i]["id"]: {v: round(variants[v][i], 4) for v in variants}
                         for i in range(len(records))}

    target = runtime.ROOT / "results" / "quant" / f"call_decision_{args.name}.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, indent=2) + "\n", newline="\n")
    print(json.dumps(report["results"], indent=2))


if __name__ == "__main__":
    main()
