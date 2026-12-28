# Handbook

For someone who has never done this. Read sections 1 to 3 in order, then rebuild the project with section 6.

1. [What this is](#1-what-this-is)
2. [Concepts from first principles](#2-concepts-from-first-principles)
3. [Architecture and data flow](#3-architecture-and-data-flow)
4. [File by file](#4-file-by-file)
5. [Design decisions](#5-design-decisions)
6. [Rebuild it from an empty folder](#6-rebuild-it-from-an-empty-folder)
7. [The paper experiment](#7-the-paper-experiment)
8. [What broke and how it was fixed](#8-what-broke-and-how-it-was-fixed)
9. [Exercises](#9-exercises)
10. Results, interview preparation and resume bullets: written once the measurements exist

## 1. What this is

A language model only produces text. To make it *do* something (check the weather, create a ticket) a program describes some functions to it, and the model answers with a structured request such as:

```
<tool_call>
{"name": "get_weather", "arguments": {"city": "Pune", "days": 3}}
</tool_call>
```

The program runs the function. This is **tool calling**, the basis of LLM "agents".

A good tool-calling model has to get four things right: whether to call anything at all, which function, which arguments, and valid syntax.

This project takes a small open model (Qwen3-0.6B), measures how well it does those four things, fine-tunes it, measures again on the same frozen tests, serves it with a request batcher written from scratch, and compares that server with vLLM, a widely used one.

## 2. Concepts from first principles

Learn them in this order. All resources are free.

**Tokens.** A model reads numbers, not characters. A *tokenizer* cuts text into pieces and maps each to an integer. This model has a vocabulary of about 150,000.
Resource: [Hugging Face LLM course, tokenizers](https://huggingface.co/learn/llm-course/chapter6/1).

**What the model computes.** Given tokens so far, it outputs one score (a **logit**) for every word in the vocabulary. *Greedy decoding* takes the highest, appends it, and repeats.
Resource: [Karpathy, Let's build GPT](https://www.youtube.com/watch?v=kCc8FmEb1nY).

**Transformer and attention.** Each layer lets every token look at earlier tokens (attention) and then transforms it (a small feed-forward network).
Resource: [The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/).

**Chat template.** A model is trained on one exact layout of system text, tools and messages. `apply_chat_template` produces it. Using a different layout at training and serving time silently ruins accuracy.
Resource: [chat templates](https://huggingface.co/docs/transformers/chat_templating).

**Loss.** Training makes the correct next token more likely. The penalty is **cross-entropy**: minus the log of the probability the model gave the correct token. We count it only on the assistant's answer, not on the prompt.

**Gradient descent.** The gradient says how each weight should change to lower the loss. AdamW is the usual update rule. The **learning rate** sets the step size; we raise it gently at the start (warm-up) and lower it along a cosine curve.
Resource: [PyTorch basics](https://pytorch.org/tutorials/beginner/basics/intro.html).

**Gradient accumulation.** To get the effect of a large batch on a small GPU, add up gradients over several small batches before one update.

**Gradient checkpointing.** The backward pass needs the values computed in the forward pass. Instead of storing all of them, store a few and recompute the rest. Less memory, more time.

**LoRA.** Freeze the model. For each chosen weight matrix `W`, learn two thin matrices `A` and `B` and use `W + B·A·(alpha/r)`. Only `A` and `B` train, so memory and files stay small.
Resource: [LoRA paper](https://arxiv.org/abs/2106.09685).

**QLoRA.** The same, with the frozen weights stored in 4 bits.
Resource: [QLoRA paper](https://arxiv.org/abs/2305.14314).

**Quantization.** Weights are normally 16-bit numbers. Store each as one of 256 values (int8) or 16 values (4-bit) plus a scale, and the model needs less memory. The cost is rounding error.
Resource: [quantization concepts](https://huggingface.co/docs/transformers/quantization/concept_guide).

**Prefill, decode and the KV cache.** Processing the prompt is *prefill*. Each later token is a *decode* step. Attention needs the keys and values of all earlier tokens, so they are kept in the **KV cache** instead of recomputed.

**Batching.** A GPU does many sequences at once almost as fast as one. *Static batching* runs a group until its longest member finishes. *Continuous batching* lets a new request take a slot as soon as one finishes.
Resources: [Orca paper](https://www.usenix.org/conference/osdi22/presentation/yu), [vLLM paper](https://arxiv.org/abs/2309.06180).

**Latency, throughput, p50, p99.** *Latency* is the wait for one request. *Throughput* is output tokens per second across all requests. *p50* is the middle latency; *p99* is the latency that 99% of requests beat.

**Train, validation, test.** Train on the first, choose settings with the second, report on the third, which influences nothing. Testing on functions seen in training would measure memory, not skill.

## 3. Architecture and data flow

```
public datasets ──download_data.py──> data/raw/
                                          │ build_data.py (one shared format, split by function name)
                     ┌────────────────────┼─────────────────────┐
              train.jsonl        validation.jsonl         data/test/ (frozen, hashed)
                     └─────── train.py ───┘                     │
                                  │ LoRA adapter                │
                               merge.py ──> models/merged ──> evaluate.py ──> results/eval
                                                  │
                        ┌─────────────────────────┼──────────────────┐
                   serve.py (ours)              vLLM          export_onnx.py
                        └── loadtest.py, eval_server.py ──┘     browser demo
                                  results/bench, results/server_eval
```

Inside our server:

```
HTTP request -> app.py -> inbox -> Scheduler.step() -> TorchBackend (GPU) -> tokens -> streamed back
                                   who runs together    one forward pass, KV cache
```

## 4. File by file

| File | What it does |
|---|---|
| `src/toolcall/data.py` | Converts Glaive, ToolACE, Hermes and BFCL into one record format |
| `scripts/build_data.py` | Filters, deduplicates, splits, writes hashes to `results/data_manifest.json` |
| `src/toolcall/prompting.py` | The single definition of the prompt and target text |
| `src/toolcall/scoring.py` | Parses model output and scores it |
| `src/toolcall/train.py` | LoRA/QLoRA training loop in plain PyTorch |
| `src/toolcall/quantize.py` | 4-bit round-to-nearest written out |
| `src/toolcall/runtime.py` | Model loading and run metadata (GPU, versions, commit) |
| `src/toolcall/serve/scheduler.py` | Batching policy; no model code, so it is testable alone |
| `src/toolcall/serve/backend.py` | Batched generation with a KV cache that rows join and leave |
| `src/toolcall/serve/app.py` | `/v1/completions`, same shape as vLLM's |
| `scripts/run_experiments.sh` | Every training and accuracy run, in order |
| `scripts/bench.sh`, `scripts/setup_wsl.sh` | vLLM comparison in Linux |
| `scripts/loadtest.py`, `scripts/eval_server.py` | Timing and accuracy against a running server |
| `scripts/report.py` | Builds `results/REPORT.md` from the result files |
| `demo/` | Static web page that runs the model in the browser |

### How the serving cache works

All running requests share one tensor per layer, shaped `(rows, heads, length, head size)`. Rows have different lengths, so shorter ones are **padded on the left**, and a mask marks padding. Left padding keeps every row's newest token in the last column.

- A new request is prefilled alone, then its cache is padded to the common width and stacked under the others.
- A finished row is removed by indexing; columns that are now padding in all rows are cut.
- Each row tracks its own *position*, so padding does not shift its position numbers.

`tests/test_backend.py` checks that this gives the same tokens as running each prompt on its own.

## 5. Design decisions

| Decision | Chosen | Alternatives | Trade-off |
|---|---|---|---|
| Base model | Qwen3-0.6B | Qwen2.5-1.5B, Llama 3.2 1B, Granite | Fits 8 GB with room to batch, has native `<tool_call>` tokens, Apache 2.0. Lower ceiling than larger models |
| Data | Glaive, ToolACE, Hermes | xLAM-60k | All ungated and Apache 2.0, so anyone can rebuild. xLAM is cleaner but needs accepted terms |
| Test split | By function name | Random rows | Random rows leak functions into the test set and inflate scores. The price is that many mixed-function records are dropped |
| Outside test | BFCL v3, functions removed from training | Only our split | Ours shares the training data's style; BFCL does not |
| Turns | One decision point per conversation | Every turn | Keeps sources balanced and scoring simple. Multi-turn skill is not measured |
| Argument scoring | Exact values, case ignored | Executing calls, LLM judge | Deterministic and free. Penalises correct paraphrases, especially on our own split, which has one accepted answer |
| Training loop | Written in PyTorch | `transformers.Trainer`, TRL | Every step can be explained. Fewer features: no resume, one GPU |
| LoRA targets | All attention and MLP projections, rank 16 | Attention only, higher rank | Small adapter with broad reach |
| Choosing the checkpoint | Lowest validation loss | Validation accuracy | Cheap. Loss and tool-call accuracy can disagree |
| Scheduler | Separate from the model | One class | Testable with a fake backend in milliseconds |
| Admission | Prefill new requests between decode steps | Chunked prefill | Simple. A long prompt delays every running request |
| Cache | Re-stack dense tensors | Paged blocks as in vLLM | Easy to follow. Copies the whole cache every step, which limits throughput |
| Demo | Static page, model in browser | Gradio Space | Free accounts cannot create Gradio or Docker Spaces on CPU. The first visit is a large download |

## 6. Rebuild it from an empty folder

Needs: Windows 11, an NVIDIA GPU with 8 GB, Python 3.11, [uv](https://docs.astral.sh/uv/), Git. Commands are PowerShell, run from the project folder.

**1. Get the code and install.** To write it yourself instead, create the files in the order of section 4 and check each with its test.

```powershell
git clone https://github.com/Sanskar121543/tool-calling-finetune.git
```

```powershell
cd tool-calling-finetune
```

```powershell
uv venv --python 3.11 .venv
```

```powershell
uv pip install --python .venv\Scripts\python.exe -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu126 --index-strategy unsafe-best-match
```

```powershell
uv pip install --python .venv\Scripts\python.exe -e . --no-deps
```

**2. Download and build the data.** A few hundred MB.

```powershell
.venv\Scripts\python.exe scripts\download_data.py
```

```powershell
.venv\Scripts\python.exe scripts\build_data.py
```

Expected: a JSON summary with 24,498 train, 500 validation, 1,500 unseen-tools, 1,240 BFCL and 160 call-decision examples. `results/data_manifest.json` should be unchanged in `git diff`; if it changed, your test sets differ and results are not comparable.

**3. Run the tests.** Expected: all pass. The model tests build tiny random models, so nothing large is loaded.

```powershell
.venv\Scripts\python.exe -m pytest -q
```

**4. Train and evaluate.** Several hours. Close other GPU programs first. In Git Bash:

```
bash scripts/run_experiments.sh
```

It scores the base model, trains LoRA and scores it, does the same for QLoRA, merges, compares quantizations and runs the paper experiment. Training prints a loss every 25 steps; it should fall quickly, then slowly.

**5. Set up vLLM in WSL, then benchmark.**

```powershell
wsl -d Ubuntu -- bash scripts/setup_wsl.sh
```

```powershell
wsl -d Ubuntu -- bash scripts/bench.sh
```

**6. Build the report.**

```powershell
.venv\Scripts\python.exe scripts\report.py
```

## 7. The paper experiment

**Source.** Wu, Dhiman, Koshiyama, [Which Decisions Low-Bit Quantization Breaks, and How to Predict Them](https://arxiv.org/abs/2608.06564), preprint under review, 2026.

**Their idea in plain words.** Shrinking a model to 4 bits can make it stop calling tools. At the first token of its answer the model is choosing between "start a tool call" and "start a sentence". The difference of those two logits is the **margin**: positive means call. A **flip** is the margin changing sign after quantization.

**Their number.** For Qwen3-0.6B with 4-bit round-to-nearest: 35.0% flips on items that need a call, 27.5% on items that need a reply (Table 8).

**Our version.** `scripts/call_decision.py` measures the same margin on 80 + 80 BFCL items with three versions of the weights: 16-bit, our own round-to-nearest (`quantize.py`), and NF4 (not in the paper). It does this for the base model and again after fine-tuning. The second part is our extension: does training for tool calls make the decision sturdier?

**Why this is a partial replication.** The paper does not publish which 160 items it used, its exact rounding formula, or whether thinking mode was off. So a different number is not evidence that either side is wrong. Say this in an interview before being asked.

**How round-to-nearest works.** Take 64 neighbouring weights in a row. Find their range (stretched to include zero). Split it into 15 equal steps, giving 16 levels. Replace every weight by the nearest level. The error is at most half a step, and one large outlier widens the step for all 64.

## 8. What broke and how it was fixed

| Problem | Cause | Fix |
|---|---|---|
| Data build crashed with `KeyError: 'name'` | Some ToolACE rows list tools without a name | Skip those rows |
| Model load tried to download GPU kernel code, then failed on `import triton` | A newer `transformers` default pulls kernels from the Hub | Set `USE_HUB_KERNELS=NO` in `toolcall/__init__.py` |
| `The paging file is too small` while loading | Another training job and a Linux VM had used most memory | Wait for the job to finish |
| GPU out of memory at the first step | Scores were built for every token position over a ~150,000-word vocabulary | Build them only where a token is predicted |
| Still out of memory | Every layer's intermediate values were stored for long examples | Gradient checkpointing; the trial run then peaked at 5.38 GB |
| Scheduler tests failed for static batching | The fake backend assumed a finished row keeps counting down | A finished row repeats its stop token; the test now allows it |

## 9. Exercises

Each file in `exercises/` has empty functions. Fill them in without opening the original, then run the same tests the original passes.

| # | Rewrite | File | Check (PowerShell) |
|---|---|---|---|
| 1 | Scoring | `exercises/scoring.py` | `$env:SCORING_MODULE="exercises.scoring"; .venv\Scripts\python.exe -m pytest tests\test_scoring.py` |
| 2 | Training step | `exercises/train_step.py` | `$env:TRAIN_MODULE="exercises.train_step"; .venv\Scripts\python.exe -m pytest tests\test_train.py` |
| 3 | Batching scheduler | `exercises/scheduler.py` | `$env:SCHEDULER_MODULE="exercises.scheduler"; .venv\Scripts\python.exe -m pytest tests\test_scheduler.py` |

Hints, if stuck:

1. Scoring: handle booleans before numbers, because Python treats `True == 1`. Match calls as a one-to-one pairing, not by position.
2. Training: the output at position `t` is compared with the label at `t+1`. Divide by the number of scored tokens in the whole group, not per batch.
3. Scheduler: keep your list of requests in the same order as the backend's rows. Decode first, then admit.
