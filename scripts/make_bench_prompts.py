"""Freeze 200 prompts from the unseen-tools test set for load testing."""
import json
import random

from toolcall import runtime
from toolcall.prompting import render_prompt

if __name__ == "__main__":
    path = runtime.ROOT / "data" / "test" / "unseen_tools.jsonl"
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    tokenizer = runtime.load_tokenizer()
    target = runtime.ROOT / "data" / "bench" / "prompts.jsonl"
    target.parent.mkdir(parents=True, exist_ok=True)
    chosen = random.Random(0).sample(records, 200)
    target.write_text("".join(
        json.dumps({"id": r["id"], "prompt": render_prompt(tokenizer, r)}, ensure_ascii=False) + "\n"
        for r in chosen), encoding="utf-8", newline="\n")
    print(f"wrote {len(chosen)} prompts to {target}")
