"""LoRA / QLoRA training with a plain PyTorch loop."""
import json
import math
import random
import time

import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

from toolcall import runtime
from toolcall.prompting import render_prompt, render_target

IGNORE = -100
TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def encode(tokenizer, records, max_tokens):
    """Token ids plus labels that only score the assistant's answer."""
    examples = []
    for record in records:
        prompt = tokenizer(render_prompt(tokenizer, record), add_special_tokens=False)["input_ids"]
        answer = tokenizer(render_target(record), add_special_tokens=False)["input_ids"]
        if len(prompt) + len(answer) <= max_tokens:
            examples.append((prompt + answer, [IGNORE] * len(prompt) + answer))
    return examples


def collate(examples, pad_id):
    width = max(len(ids) for ids, _ in examples)
    ids = torch.full((len(examples), width), pad_id)
    labels = torch.full((len(examples), width), IGNORE)
    mask = torch.zeros((len(examples), width), dtype=torch.long)
    for row, (tokens, targets) in enumerate(examples):
        ids[row, :len(tokens)] = torch.tensor(tokens)
        labels[row, :len(targets)] = torch.tensor(targets)
        mask[row, :len(tokens)] = 1
    return {"input_ids": ids, "attention_mask": mask, "labels": labels}


def make_batches(examples, batch_size, rng):
    """Group similar lengths to waste less work on padding, then shuffle the groups."""
    order = list(range(len(examples)))
    rng.shuffle(order)
    chunk = batch_size * 50
    batches = []
    for start in range(0, len(order), chunk):
        block = sorted(order[start:start + chunk], key=lambda i: len(examples[i][0]))
        batches += [block[i:i + batch_size] for i in range(0, len(block), batch_size)]
    rng.shuffle(batches)
    return [[examples[i] for i in batch] for batch in batches]


def learning_rate(step, total, warmup, peak):
    """Linear warm-up, then cosine decay to zero."""
    if step < warmup:
        return peak * (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return peak * 0.5 * (1 + math.cos(math.pi * progress))


def token_loss(model, batch):
    """Summed cross-entropy over the answer tokens. Position t predicts token t+1."""
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    targets = batch["labels"][:, 1:]
    scored = targets != IGNORE
    with torch.autocast(batch["input_ids"].device.type, dtype=torch.bfloat16):
        hidden = base.model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
                            use_cache=False).last_hidden_state
        # The vocabulary is large, so build logits only where there is a token to predict.
        logits = base.lm_head(hidden[:, :-1][scored])
    return torch.nn.functional.cross_entropy(logits.float(), targets[scored], reduction="sum")


def scored_tokens(batch):
    return (batch["labels"][:, 1:] != IGNORE).sum().item()


def train_step(model, optimizer, group, clip):
    """One optimiser update from several small batches (gradient accumulation)."""
    device = next(model.parameters()).device
    # Average over scored tokens in the whole group, not over batches.
    tokens = sum(map(scored_tokens, group))
    running = 0.0
    for batch in group:
        loss = token_loss(model, {k: v.to(device) for k, v in batch.items()}) / tokens
        loss.backward()
        running += loss.item()
    torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    return running


@torch.no_grad()
def validation_loss(model, examples, batch_size, pad_id):
    model.eval()
    total, count = 0.0, 0
    ordered = sorted(examples, key=lambda e: len(e[0]))
    for start in range(0, len(ordered), batch_size):
        batch = {k: v.cuda() for k, v in collate(ordered[start:start + batch_size], pad_id).items()}
        total += token_loss(model, batch).item()
        count += scored_tokens(batch)
    model.train()
    return total / count


def train(config, log_path, output_dir):
    random.seed(config["seed"])
    torch.manual_seed(config["seed"])
    rng = random.Random(config["seed"])
    tokenizer = runtime.load_tokenizer()

    def load(name):
        path = runtime.ROOT / "data" / "processed" / f"{name}.jsonl"
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]

    train_set = encode(tokenizer, load("train")[:config["limit"]], config["max_tokens"])
    validation_set = encode(tokenizer, load("validation"), config["max_tokens"])

    quantize = "nf4" if config["qlora"] else None
    model = runtime.load_model(quantize, dtype=torch.bfloat16 if config["qlora"] else torch.float32)
    model.config.use_cache = False
    if config["qlora"]:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)
    model = get_peft_model(model, LoraConfig(
        r=config["rank"], lora_alpha=config["alpha"], lora_dropout=config["dropout"],
        target_modules=TARGET_MODULES, task_type="CAUSAL_LM"))
    # Recompute activations in the backward pass instead of storing them, to fit in 8 GB.
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    trainable, total_parameters = model.get_nb_trainable_parameters()

    accumulate = config["accumulate"]
    steps_per_epoch = math.ceil(math.ceil(len(train_set) / config["batch_size"]) / accumulate)
    total_steps = steps_per_epoch * config["epochs"]
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                  lr=config["learning_rate"], weight_decay=config["weight_decay"])

    log_path.parent.mkdir(parents=True, exist_ok=True)
    log = log_path.open("w", encoding="utf-8", newline="\n")

    def write(entry):
        log.write(json.dumps(entry) + "\n")
        log.flush()
        print(entry, flush=True)

    write({"config": config, "environment": runtime.environment(), "train_examples": len(train_set),
           "validation_examples": len(validation_set), "trainable_parameters": trainable,
           "total_parameters": total_parameters, "total_steps": total_steps})

    torch.cuda.reset_peak_memory_stats()
    started, step, best = time.perf_counter(), 0, float("inf")
    pad_id = tokenizer.pad_token_id
    for epoch in range(config["epochs"]):
        batches = make_batches(train_set, config["batch_size"], rng)
        for start in range(0, len(batches), accumulate):
            group = [collate(b, pad_id) for b in batches[start:start + accumulate]]
            rate = learning_rate(step, total_steps, config["warmup"], config["learning_rate"])
            for parameters in optimizer.param_groups:
                parameters["lr"] = rate
            running = train_step(model, optimizer, group, config["clip"])
            step += 1

            if step % config["log_every"] == 0:
                write({"step": step, "epoch": epoch, "train_loss": round(running, 4), "lr": rate,
                       "seconds": round(time.perf_counter() - started, 1)})
            if step % config["eval_every"] == 0 or step == total_steps:
                value = validation_loss(model, validation_set, config["batch_size"], pad_id)
                write({"step": step, "validation_loss": round(value, 4)})
                if value < best:
                    best = value
                    model.save_pretrained(output_dir)

    write({"finished": True, "best_validation_loss": round(best, 4),
           "seconds": round(time.perf_counter() - started, 1),
           "peak_gpu_memory_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2)})
    log.close()
