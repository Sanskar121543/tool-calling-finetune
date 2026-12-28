"""Build results/REPORT.md from the result files. No number is typed by hand.

    python scripts/report.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

METRICS = {
    "exact_match": "Exact match",
    "call_or_not_accuracy": "Call or reply decision",
    "function_name_accuracy": "Right function name",
    "exact_match_when_call_needed": "Exact match, call needed",
    "no_call_accuracy": "Correctly made no call",
    "well_formed_calls": "Well-formed calls",
    "schema_valid_calls": "Schema-valid calls",
}
SET_TITLES = {"unseen_tools": "Unseen tools (our held-out split)", "bfcl": "BFCL v3 (public benchmark)"}


def load(folder, name):
    path = RESULTS / folder / f"{name}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines) + "\n"


def percent(entry):
    return "-" if not entry else f"{100 * entry['value']:.1f}%"


def accuracy_tables(folder, runs):
    reports = {label: load(folder, name) for name, label in runs}
    reports = {label: r for label, r in reports.items() if r}
    if not reports:
        return ""
    out = ""
    for key, title in SET_TITLES.items():
        first = next(iter(reports.values()))["sets"][key]["overall"]
        rows = [[text, (first[m] or {}).get("n", "-"), *(percent(r["sets"][key]["overall"][m]) for r in reports.values())]
                for m, text in METRICS.items()]
        # "Well-formed" and "schema-valid" are taken over the calls each model made.
        out += f"\n### {title}\n\n" + table(["Metric", "n (first column)", *reports], rows)
    return out


def quantization_table():
    runs = [("lora", "bf16"), ("lora_int8", "int8"), ("lora_nf4", "NF4 4-bit"), ("lora_rtn4", "RTN 4-bit (ours)")]
    rows = []
    for name, label in runs:
        report = load("eval", name)
        if not report:
            continue
        sets = report["sets"]
        seconds = sum(s["seconds"] for s in sets.values())
        rows.append([label, percent(sets["unseen_tools"]["overall"]["exact_match"]),
                     percent(sets["bfcl"]["overall"]["exact_match"]),
                     report["memory_gb"]["after_loading"], report["memory_gb"]["peak_while_generating"],
                     round(seconds)])
    if not rows:
        return ""
    note = "\nRTN is simulated (rounded values stored as 16-bit floats), so its memory and time say nothing.\n"
    return table(["Variant", "Unseen tools exact", "BFCL exact", "GPU GB after load", "GPU GB peak",
                  "Seconds for both sets"], rows) + note


def decision_table():
    rows = []
    for name, label in [("base", "Base model"), ("lora", "After LoRA")]:
        report = load("quant", f"call_decision_{name}")
        if not report:
            continue
        for variant, entry in report["results"].items():
            flips = [entry.get(k) for k in ("flip_call_items", "flip_reply_items")]
            rows.append([label, {"full": "bf16", "rtn4": "RTN 4-bit", "nf4": "NF4 4-bit"}[variant],
                         f"{entry['calls_on_call_items']}/{entry['call_items']}",
                         f"{entry['calls_on_reply_items']}/{entry['reply_items']}",
                         *(f"{f['percent']}% ({f['flips']}/{f['items']})" if f else "-" for f in flips)])
    if not rows:
        return ""
    ours = table(["Model", "Weights", "Calls when it should", "Calls when it should not",
                  "Flips, call items", "Flips, reply items"], rows)
    paper = ("\nPaper's figures for comparison (Wu et al., arXiv 2608.06564, Table 8; Qwen3-0.6B base, "
             "4-bit round-to-nearest): flips on 35.0% of call items and 27.5% of reply items. "
             "Their items and exact quantizer are not published, so this is a partial replication.\n")
    return ours + paper


def bench_tables():
    runs = [("ours_sequential", "Ours, no batching"), ("ours_static", "Ours, static"),
            ("ours_continuous", "Ours, continuous"), ("vllm", "vLLM")]
    rows = []
    for name, label in runs:
        report = load("bench", name)
        for level in (report or {}).get("levels", []):
            rows.append([label, level["concurrency"], level["output_tokens_per_second"],
                         level["latency_p50"], level["latency_p99"], level["first_token_p50"],
                         level["peak_gpu_memory_mb"]])
    if not rows:
        return ""
    return table(["Server", "Concurrent clients", "Output tokens/s", "p50 latency s", "p99 latency s",
                  "p50 first token s", "Peak GPU MB"], rows)


def main():
    sections = [
        ("Accuracy before and after fine-tuning",
         accuracy_tables("eval", [("baseline", "Base"), ("lora", "LoRA"), ("qlora", "QLoRA")])),
        ("Quantization (LoRA model)", quantization_table()),
        ("Does 4-bit rounding change the call decision?", decision_table()),
        ("Serving benchmarks", bench_tables()),
        ("Accuracy through each server", accuracy_tables(
            "server_eval", [("ours_continuous", "Ours, continuous"), ("vllm", "vLLM")])),
    ]
    text = "# Results\n\nGenerated by `scripts/report.py`. Do not edit.\n"
    text += "".join(f"\n## {title}\n\n{body}" for title, body in sections if body)
    (RESULTS / "REPORT.md").write_text(text, encoding="utf-8", newline="\n")
    print(text)


if __name__ == "__main__":
    main()
