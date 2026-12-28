"""Build train/validation/test files. Test data is split by function name, so no
tool in a test set was ever seen in training."""
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

from toolcall import data

ROOT = Path(__file__).resolve().parents[1]
RAW, OUT = ROOT / "data" / "raw", ROOT / "data" / "processed"
TEST = ROOT / "data" / "test"

SEED = 0
MAX_CHARS = 6000
TEST_SIZE, VALIDATION_SIZE = 1500, 500
TRAIN_CAPS = {"glaive": 24000, "toolace": 11300, "hermes": 1893}
BFCL_CATEGORIES = ["simple", "multiple", "parallel", "parallel_multiple", "irrelevance"]


# 80 items that need a call and 80 that do not, for the call-or-not decision study.
DECISION_ITEMS = 80


def read_lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_lines(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records),
                    encoding="utf-8", newline="\n")


def bucket(name):
    """Stable split for a function name: 0-11 test, 12-15 validation, else train."""
    value = int(hashlib.sha1(name.strip().lower().encode()).hexdigest(), 16) % 100
    return "test" if value < 12 else "validation" if value < 16 else "train"


def main():
    bfcl = []
    for category in BFCL_CATEGORIES:
        answers = RAW / f"bfcl_{category}_answers.json"
        bfcl += data.bfcl(category, read_lines(RAW / f"bfcl_{category}.json"),
                          read_lines(answers) if answers.exists() else [])
    decision = []
    for category, should_call in [("live_simple", True), ("live_irrelevance", False)]:
        records = list(data.bfcl(category, read_lines(RAW / f"bfcl_{category}.json"), []))
        for record in records[:DECISION_ITEMS]:
            decision.append(record | {"should_call": should_call})
    bfcl_names = {t["name"].lower() for r in bfcl + decision for t in r["tools"]}

    splits = {"train": [], "validation": [], "test": []}
    dropped, seen = Counter(), set()
    for source in data.CONVERTERS:
        rows = json.loads((RAW / f"{source}.json").read_text(encoding="utf-8"))
        records = list(data.convert(source, rows, SEED))
        dropped[f"{source}: unparsable or unusable"] = len(rows) - len(records)
        for record in records:
            names = {t["name"].lower() for t in record["tools"]}
            buckets = {bucket(n) for n in names}
            key = json.dumps([sorted(names), record["messages"]], sort_keys=True)
            if len(json.dumps([record["tools"], record["messages"], record["reference"]])) > MAX_CHARS:
                dropped[f"{source}: too long"] += 1
            elif len(buckets) > 1:
                dropped[f"{source}: mixes functions from different splits"] += 1
            elif names & bfcl_names:
                dropped[f"{source}: uses a BFCL function name"] += 1
            elif key in seen:
                dropped[f"{source}: duplicate"] += 1
            else:
                seen.add(key)
                splits[buckets.pop()].append(record)

    rng = random.Random(SEED)
    for records in splits.values():
        rng.shuffle(records)
    taken = Counter()
    train = []
    for record in splits["train"]:
        if taken[record["source"]] < TRAIN_CAPS[record["source"]]:
            taken[record["source"]] += 1
            train.append(record)
    validation = splits["validation"][:VALIDATION_SIZE]
    test = splits["test"][:TEST_SIZE]

    write_lines(OUT / "train.jsonl", train)
    write_lines(OUT / "validation.jsonl", validation)
    write_lines(TEST / "unseen_tools.jsonl", test)
    write_lines(TEST / "bfcl.jsonl", bfcl)
    write_lines(TEST / "call_decision.jsonl", decision)

    def describe(records):
        return {"examples": len(records),
                "with_call": sum(r.get("should_call", bool(r["gold"])) for r in records),
                "by_source": dict(sorted(Counter(r["source"] for r in records).items()))}

    manifest = {
        "seed": SEED,
        "sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(TEST.glob("*.jsonl"))},
        "splits": {"train": describe(train), "validation": describe(validation),
                   "unseen_tools": describe(test), "bfcl": describe(bfcl),
                   "call_decision": describe(decision)},
        "dropped": dict(sorted(dropped.items())),
    }
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "data_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", newline="\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
