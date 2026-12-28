"""The batched KV cache must give the same tokens as running each prompt alone."""
import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from toolcall.serve.backend import TorchBackend
from toolcall.serve.scheduler import Request, Scheduler

PROMPTS = [[5, 9, 2], [7, 1, 8, 3, 4, 6, 2, 9], [3], [11, 12, 13, 14, 15]]
LENGTHS = [9, 3, 6, 7]


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    config = Qwen3Config(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                         num_attention_heads=4, num_key_value_heads=2, head_dim=8,
                         attn_implementation="sdpa")
    return Qwen3ForCausalLM(config).double().eval()


def alone(model, prompt, length):
    output = model.generate(torch.tensor([prompt]), max_new_tokens=length, do_sample=False,
                            eos_token_id=None, pad_token_id=0)
    return output[0, len(prompt):].tolist()


@pytest.mark.parametrize("mode", ["static", "continuous"])
def test_batched_output_matches_one_at_a_time(model, mode):
    scheduler = Scheduler(TorchBackend(model, pad_id=0), mode, max_batch=2)
    requests = [Request(prompt=p, max_tokens=n) for p, n in zip(PROMPTS, LENGTHS)]
    for request in requests:
        scheduler.submit(request)
    while not scheduler.idle:
        scheduler.step()
    assert [r.output for r in requests] == [alone(model, p, n) for p, n in zip(PROMPTS, LENGTHS)]
