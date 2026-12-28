"""Generate answers for the frozen test sets and score them.

    python scripts/evaluate.py --name baseline
    python scripts/evaluate.py --name lora --adapter models/lora
"""
import argparse
import json
import time

import torch

from toolcall import runtime, scoring
from toolcall.prompting import render_prompt

SETS = ["unseen_tools", "bfcl"]


def generate(model, tokenizer, prompts, batch_size, max_new_tokens):
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    outputs = [None] * len(prompts)
    stop = tokenizer.convert_tokens_to_ids("<|im_end|>")
    for start in range(0, len(order), batch_size):
        indices = order[start:start + batch_size]
        batch = tokenizer([prompts[i] for i in indices], return_tensors="pt", padding=True,
                          add_special_tokens=False).to(model.device)
        with torch.inference_mode():
            generated = model.generate(**batch, max_new_tokens=max_new_tokens, do_sample=False,
                                       temperature=None, top_p=None, top_k=None,
                                       eos_token_id=stop, pad_token_id=tokenizer.pad_token_id)
        texts = tokenizer.batch_decode(generated[:, batch["input_ids"].shape[1]:], skip_special_tokens=False)
        for i, text in zip(indices, texts):
            outputs[i] = text.split("<|im_end|>")[0].replace(tokenizer.pad_token, "")
        print(f"  {min(start + batch_size, len(order))}/{len(order)}", flush=True)
    return outputs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--adapter")
    parser.add_argument("--quantize", choices=["int8", "nf4", "rtn4"])
    parser.add_argument("--model", help="local merged model; base model if omitted")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-new-tokens", type=int, default=384)
    args = parser.parse_args()

    tokenizer = runtime.load_tokenizer()
    model = runtime.load_model(args.quantize, args.adapter, path=args.model).eval()
    weights_gb = torch.cuda.memory_allocated() / 2**30
    report = {"name": args.name, "settings": vars(args), "environment": runtime.environment(), "sets": {}}

    for name in SETS:
        path = runtime.ROOT / "data" / "test" / f"{name}.jsonl"
        records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        print(f"{name}: {len(records)} examples", flush=True)
        started = time.perf_counter()
        outputs = generate(model, tokenizer, [render_prompt(tokenizer, r) for r in records],
                           args.batch_size, args.max_new_tokens)
        seconds = time.perf_counter() - started
        results = [scoring.score_example(output, record) for output, record in zip(outputs, records)]
        by_source = {}
        for source in sorted({r["source"] for r in records}):
            by_source[source] = scoring.summarise([s for s, r in zip(results, records) if r["source"] == source])
        report["sets"][name] = {"overall": scoring.summarise(results), "by_source": by_source,
                                "seconds": round(seconds, 1)}

        predictions = runtime.ROOT / "results" / "predictions" / f"{args.name}_{name}.jsonl"
        predictions.parent.mkdir(parents=True, exist_ok=True)
        predictions.write_text("".join(
            json.dumps({"id": r["id"], "output": o, "correct": s["correct"]}, ensure_ascii=False) + "\n"
            for r, o, s in zip(records, outputs, results)), encoding="utf-8", newline="\n")
        print(json.dumps(report["sets"][name]["overall"], indent=2), flush=True)

    report["memory_gb"] = {"after_loading": round(weights_gb, 3),
                           "peak_while_generating": round(torch.cuda.max_memory_allocated() / 2**30, 3)}
    target = runtime.ROOT / "results" / "eval" / f"{args.name}.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, indent=2) + "\n", newline="\n")


if __name__ == "__main__":
    main()
