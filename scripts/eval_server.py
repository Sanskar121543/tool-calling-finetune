"""Score a running server on the frozen test sets, to check it answers as well as
plain generation does.

    python scripts/eval_server.py --url http://127.0.0.1:8000 --name ours_continuous
"""
import argparse
import asyncio
import json
from pathlib import Path

import httpx

from toolcall import scoring

ROOT = Path(__file__).resolve().parents[1]
SETS = ["unseen_tools", "bfcl"]


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", default="model")
    parser.add_argument("--name", required=True)
    parser.add_argument("--max-tokens", type=int, default=384)
    parser.add_argument("--concurrency", type=int, default=16)
    args = parser.parse_args()

    from toolcall import runtime
    from toolcall.prompting import render_prompt

    tokenizer = runtime.load_tokenizer()
    report = {"name": args.name, "settings": vars(args), "sets": {}}
    gate = asyncio.Semaphore(args.concurrency)

    async with httpx.AsyncClient(timeout=600, limits=httpx.Limits(max_connections=None)) as client:
        async def complete(prompt):
            async with gate:
                response = await client.post(f"{args.url}/v1/completions", json={
                    "model": args.model, "prompt": prompt, "max_tokens": args.max_tokens,
                    "temperature": 0, "skip_special_tokens": False})
                response.raise_for_status()
                return response.json()["choices"][0]["text"].split("<|im_end|>")[0]

        for name in SETS:
            path = ROOT / "data" / "test" / f"{name}.jsonl"
            records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
            outputs = await asyncio.gather(*(complete(render_prompt(tokenizer, r)) for r in records))
            results = [scoring.score_example(o, r) for o, r in zip(outputs, records)]
            report["sets"][name] = {"overall": scoring.summarise(results)}
            print(name, json.dumps(report["sets"][name]["overall"]), flush=True)

    target = ROOT / "results" / "server_eval" / f"{args.name}.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, indent=2) + "\n", newline="\n")


if __name__ == "__main__":
    asyncio.run(main())
