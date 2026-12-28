"""Round-to-nearest quantization, written out so every step is visible.

Weights are rounded and then stored back as floats ("fake quantization"). This
measures the accuracy cost of low precision; it does not save memory or time.
"""
import torch


def round_to_nearest(weight, bits=4, group_size=64):
    """Give each run of `group_size` weights in a row its own scale and zero point."""
    rows, columns = weight.shape
    padded = torch.nn.functional.pad(weight.float(), (0, -columns % group_size))
    groups = padded.view(rows, -1, group_size)
    # The range always includes zero, so zero (and the padding) is stored exactly.
    low = groups.amin(-1, keepdim=True).clamp(max=0)
    high = groups.amax(-1, keepdim=True).clamp(min=0)
    levels = 2 ** bits - 1
    scale = (high - low).clamp(min=1e-12) / levels
    zero_point = torch.round(-low / scale)
    codes = torch.clamp(torch.round(groups / scale) + zero_point, 0, levels)
    restored = (codes - zero_point) * scale
    return restored.view(rows, -1)[:, :columns].to(weight.dtype)


@torch.no_grad()
def quantize_decoder(model, bits=4, group_size=64):
    """Round every linear layer inside the decoder blocks. Embeddings and the output head are left alone."""
    count = 0
    for module in model.model.layers.modules():
        if isinstance(module, torch.nn.Linear):
            module.weight.copy_(round_to_nearest(module.weight, bits, group_size))
            count += 1
    return count
