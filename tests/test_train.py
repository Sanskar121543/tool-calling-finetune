import copy
import importlib
import os

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from toolcall import train as reference

# Set TRAIN_MODULE=exercises.train_step to run these tests against your own rewrite.
student = importlib.import_module(os.environ.get("TRAIN_MODULE", "toolcall.train"))
IGNORE = -100

EXAMPLES = [([5, 6, 7, 8], [IGNORE, IGNORE, 7, 8]), ([9, 10], [IGNORE, 10]), ([1, 2, 3], [IGNORE, 2, 3])]


def tiny_model():
    torch.manual_seed(0)
    return Qwen3ForCausalLM(Qwen3Config(
        vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=1, head_dim=8))


def test_collate_pads_on_the_right_and_masks_padding():
    batch = student.collate(EXAMPLES, pad_id=0)
    assert batch["input_ids"].tolist()[1] == [9, 10, 0, 0]
    assert batch["attention_mask"].tolist()[1] == [1, 1, 0, 0]
    assert batch["labels"].tolist()[1] == [IGNORE, 10, IGNORE, IGNORE]


def test_loss_is_summed_over_shifted_answer_tokens():
    model, batch = tiny_model(), reference.collate(EXAMPLES, pad_id=0)
    with torch.no_grad():
        with torch.autocast("cpu", dtype=torch.bfloat16):
            logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
        log_probs = logits.float().log_softmax(-1)
        expected = -sum(log_probs[row, t, batch["labels"][row, t + 1]]
                        for row in range(3) for t in range(3) if batch["labels"][row, t + 1] != IGNORE)
        assert torch.isclose(student.token_loss(model, batch), expected, rtol=1e-4)


def test_learning_rate_warms_up_then_decays():
    rates = [student.learning_rate(step, total=100, warmup=10, peak=1.0) for step in range(101)]
    assert rates[0] == 0.1 and rates[9] == 1.0 and rates[100] < 1e-9
    assert abs(rates[55] - 0.5) < 1e-9
    assert rates[10:] == sorted(rates[10:], reverse=True)


def test_one_step_matches_the_reference_update():
    mine, theirs = tiny_model(), tiny_model()
    group = [reference.collate(EXAMPLES[:2], 0), reference.collate(EXAMPLES[2:], 0)]
    student.train_step(mine, torch.optim.SGD(mine.parameters(), lr=0.1), copy.deepcopy(group), clip=1.0)
    reference.train_step(theirs, torch.optim.SGD(theirs.parameters(), lr=0.1), group, clip=1.0)
    for a, b in zip(mine.parameters(), theirs.parameters()):
        assert torch.allclose(a, b, atol=1e-6)
