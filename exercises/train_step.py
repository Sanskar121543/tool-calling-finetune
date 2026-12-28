"""Exercise 2: the core of the training loop. Check yourself with:

    $env:TRAIN_MODULE = "exercises.train_step"; pytest tests/test_train.py
"""
import torch

IGNORE = -100


def collate(examples, pad_id):
    """examples: [(token_ids, labels)]. Return right-padded input_ids, attention_mask, labels."""
    raise NotImplementedError


def token_loss(model, batch):
    """Summed cross-entropy where the output at position t predicts label t+1.
    Run the model under torch.autocast(device_type, dtype=torch.bfloat16)."""
    raise NotImplementedError


def learning_rate(step, total, warmup, peak):
    """Linear warm-up over `warmup` steps, then cosine decay to zero at `total`."""
    raise NotImplementedError


def train_step(model, optimizer, group, clip):
    """Accumulate gradients over every batch in `group`, average over all scored
    tokens, clip, update once. Return the mean loss."""
    raise NotImplementedError
