import torch

from toolcall.quantize import round_to_nearest


def test_error_is_at_most_half_a_step():
    torch.manual_seed(0)
    weight = torch.randn(4, 130)
    restored = round_to_nearest(weight, bits=4, group_size=64)
    for start in range(0, 130, 64):
        group = weight[:, start:start + 64]
        step = (group.amax(-1).clamp(min=0) - group.amin(-1).clamp(max=0)) / 15
        error = (restored[:, start:start + 64] - group).abs().amax(-1)
        assert torch.all(error <= step / 2 + 1e-6)


def test_uses_at_most_sixteen_values_per_group():
    restored = round_to_nearest(torch.randn(2, 64), bits=4, group_size=64)
    assert all(len(row.unique()) <= 16 for row in restored)


def test_zero_stays_zero_and_shape_is_kept():
    weight = torch.zeros(3, 70)
    weight[:, 5] = 1.5
    restored = round_to_nearest(weight)
    assert restored.shape == weight.shape and torch.all(restored[weight == 0] == 0)
