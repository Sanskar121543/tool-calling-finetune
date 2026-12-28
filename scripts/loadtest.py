"""Send the same requests to any server with a /v1/completions endpoint and time them.

    python scripts/loadtest.py --url http://127.0.0.1:8000 --name ours_continuous

Each client sends its next request as soon as the last one finishes. Output
lengths are fixed per request (ignore_eos), so every server does the same work.
"""
import argparse
import asyncio
import json
import random
import subprocess
import time
from pathlib import Path

import httpx
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PROMPTS = ROOT / "data" / "bench" / "prompts.jsonl"


def gpu_memory_mb():
    query = ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]
    return int(subprocess.run(query, capture_output=True, text=True, check=True).stdout.split()[0])


async def one_request(client, url, model, job):
    body = {"model": model, "prompt": job["prompt"], "max_tokens": job["max_tokens"], "temperature": 0,
            "ignore_eos": True, "stream": True, "stream_options": {"include_usage": True}}
    started = time.perf_counter()
    first, tokens = None, 0
    async with client.stream("POST", f"{url}/v1/completions", json=body) as response:
        response.raise_for_status()
        async for line in response.aiter_lines():
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            event = json.loads(line[6:])
            if first is None and event["choices"] and event["choices"][0]["text"]:
                first = time.perf_counter() - started
            if event.get("usage"):
                tokens = event["usage"]["completion_tokens"]
    total = time.perf_counter() - started
    return {"latency": total, "first_token": first or total, "tokens": tokens}


async def run_level(url, model, jobs, concurrency):
    queue = list(reversed(jobs))
    results, peak = [], gpu_memory_mb()
    finished = asyncio.Event()

    async def client_loop(client):
        while queue:
            results.append(await one_request(client, url, model, queue.pop()))

    async def watch_memory():
        nonlocal peak
        while not finished.is_set():
            peak = max(peak, await asyncio.to_thread(gpu_memory_mb))
            await asyncio.sleep(0.5)

    async with httpx.AsyncClient(timeout=600, limits=httpx.Limits(max_connections=None)) as client:
        watcher = asyncio.create_task(watch_memory())
        started = time.perf_counter()
        await asyncio.gather(*(client_loop(client) for _ in range(concurrency)))
        seconds = time.perf_counter() - started
        finished.set()
        await watcher

    tokens = sum(r["tokens"] for r in results)
    expected = sum(j["max_tokens"] for j in jobs)
    if tokens != expected:
        raise RuntimeError(f"server returned {tokens} tokens, expected {expected}")

    def percentile(key, q):
        return round(float(np.percentile([r[key] for r in results], q)), 3)

    return {
        "concurrency": concurrency, "requests": len(results), "seconds": round(seconds, 2),
        "requests_per_second": round(len(results) / seconds, 2),
        "output_tokens_per_second": round(tokens / seconds, 1),
        "latency_p50": percentile("latency", 50), "latency_p99": percentile("latency", 99),
        "first_token_p50": percentile("first_token", 50), "first_token_p99": percentile("first_token", 99),
        "peak_gpu_memory_mb": peak,
    }


def workload(count, seed):
    """The same prompts and output lengths for every server."""
    rng = random.Random(seed)
    prompts = [json.loads(line)["prompt"] for line in PROMPTS.read_text(encoding="utf-8").splitlines()]
    return [{"prompt": rng.choice(prompts), "max_tokens": rng.choice([16, 32, 64, 128, 256])}
            for _ in range(count)]


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", default="model")
    parser.add_argument("--name", required=True)
    parser.add_argument("--requests", type=int, default=256)
    parser.add_argument("--concurrency", type=int, nargs="+", default=[1, 4, 16, 32])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    jobs = workload(args.requests, args.seed)
    async with httpx.AsyncClient(timeout=600) as client:
        for job in jobs[:8]:  # warm up so first-time setup is not timed
            await one_request(client, args.url, args.model, job | {"max_tokens": 16})

    levels = []
    for concurrency in args.concurrency:
        runs = [await run_level(args.url, args.model, jobs, concurrency) for _ in range(args.repeats)]
        runs.sort(key=lambda r: r["output_tokens_per_second"])
        median = runs[len(runs) // 2]
        median["throughput_runs"] = [r["output_tokens_per_second"] for r in runs]
        levels.append(median)
        print(json.dumps(median), flush=True)

    target = ROOT / "results" / "bench" / f"{args.name}.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps({"name": args.name, "settings": vars(args), "levels": levels}, indent=2) + "\n",
                      newline="\n")


if __name__ == "__main__":
    asyncio.run(main())
