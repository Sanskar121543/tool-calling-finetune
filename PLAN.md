# Milestone plan

Fine-tune a small open model to call tools, then serve it with a batching server written from scratch and compare it with vLLM.

## Ground rules

- Every number in the docs comes from a file in `results/`, written by a committed script.
- The test sets are frozen, hashed and committed before any training run.
- Free tools only. Everything runs on a laptop RTX 4060 (8 GB): Windows for training, Linux under Windows (WSL2) for vLLM.

## Milestones

| # | Milestone | Deliverable | Done when |
|---|---|---|---|
| 0 | Setup | Repo, pinned environment, GPU check | A script prints the GPU and library versions into `results/env.json` |
| 1 | Data and evaluation | Train/validation/test splits, scoring code, tests | Test files and their hashes are committed; scorer unit tests pass |
| 2 | Baseline | Untouched base model scored | `results/baseline.json` |
| 3 | Fine-tune | Own training loop, LoRA and QLoRA | Before/after table on the same test sets, training logs committed |
| 4 | Server | HTTP server with no batching, static batching and continuous batching | Same outputs as plain generation; load test runs |
| 5 | Quantization | fp16 vs 8-bit vs 4-bit | Accuracy, memory and speed per variant |
| 6 | vLLM benchmark | Same model, prompts and load on both servers | Throughput, p50/p99 latency, memory, accuracy |
| 7 | Demo | Hugging Face Space | Public URL answers a tool-calling request |
| 8 | Handbook | Exercises with tests, explanations, interview questions, resume bullets | A fresh clone can be rebuilt by following `HANDBOOK.md` |

`HANDBOOK.md` is updated at the end of every milestone, not only at the end.

## The extra experiment

Wu, Dhiman and Koshiyama, [Which Decisions Low-Bit Quantization Breaks, and How to Predict Them](https://arxiv.org/abs/2608.06564) (preprint, 2026) report that rounding Qwen3-0.6B to 4 bits flips its "call a tool or not" decision on 35.0% of items that need a call and 27.5% of items that need a text reply (their Table 8).

1. Write 4-bit round-to-nearest quantization from scratch and measure the same flip rate on this model.
2. Ask a further question: after tool-calling fine-tuning, does the decision still flip as often?

It runs as part of milestone 5. The 160 items it uses are frozen with the other test sets (`data/test/call_decision.jsonl`). Their results and ours are always shown separately.

## Starting choices

| Choice | Pick | Why | Checked again at |
|---|---|---|---|
| Base model | Qwen3-0.6B (Apache 2.0, not gated) | Trains and serves in 8 GB, has a built-in tool-call format, small enough to demo for free | Milestone 2 |
| Training data | Apache 2.0, ungated sets (Glaive v2, ToolACE, Hermes) | No account or terms needed to rebuild | Milestone 1, after reading samples |
| Outside test set | BFCL v3 (Apache 2.0) | A public benchmark the model never trains on | Milestone 1 |

## Known risks

- Hugging Face has tightened what free accounts can host. The demo type is chosen at milestone 7 after checking the current rules.
- Timings from a laptop GPU vary with heat and power. Benchmarks are repeated and the spread is reported.
