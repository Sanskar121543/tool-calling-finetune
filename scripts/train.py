"""    python scripts/train.py --name lora
       python scripts/train.py --name qlora --qlora
"""
import argparse

from toolcall import runtime
from toolcall.train import train

DEFAULTS = {
    "seed": 0, "epochs": 2, "batch_size": 8, "accumulate": 2, "max_tokens": 2048,
    "rank": 16, "alpha": 32, "dropout": 0.05,
    "learning_rate": 2e-4, "weight_decay": 0.01, "warmup": 100, "clip": 1.0,
    "log_every": 25, "eval_every": 250, "limit": None,
}

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--qlora", action="store_true")
    for key, value in DEFAULTS.items():
        parser.add_argument(f"--{key.replace('_', '-')}", type=int if key == "limit" else type(value), default=value)
    config = vars(parser.parse_args())
    name = config.pop("name")
    train(config, runtime.ROOT / "results" / "train" / f"{name}.jsonl", runtime.ROOT / "models" / name)
