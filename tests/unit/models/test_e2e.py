"""Offline contracts for the E2E-Spot temporal heads, including paper GRU*."""

from types import SimpleNamespace

import pytest
import torch

from opensportslib.models.heads.builder import build_head
from opensportslib.models.utils.modules import MultiScaleGRUPrediction


@pytest.mark.parametrize("kind", ["", "gru", "deeper_gru", "gru_star", "mstcn", "asformer"])
def test_temporal_heads_preserve_frame_axis_and_train_all_stages(kind):
    model = build_head(SimpleNamespace(type=kind, feat_dim=8, num_classes=4))
    inputs = torch.randn(2, 25, 8, requires_grad=True)
    logits = model(inputs)
    assert logits.shape[-3:] == (2, 25, 4)
    logits.square().mean().backward()
    assert torch.isfinite(inputs.grad).all()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


@pytest.mark.parametrize("length", [1, 25, 100])
def test_multiscale_gru_preserves_short_and_partial_windows(length):
    model = MultiScaleGRUPrediction(3, 2, 4)
    values = torch.randn(2, length, 3, requires_grad=True)
    output = model(values)
    assert output.shape == (2, length, 2)
    output.sum().backward()
    assert torch.isfinite(values.grad).all()


@pytest.mark.parametrize("branch_index,maxima", [
    (0, [.04] * 4 + [.08] * 4 + [.12] * 4 + [.16] * 4 + [.20] * 4 + [.24] * 4 + [.25]),
    (1, [.16] * 16 + [.25] * 9),
])
def test_multiscale_gru_repeats_each_pooled_window_and_includes_the_tail(branch_index, maxima):
    model = MultiScaleGRUPrediction(1, 1, 1).eval()
    # Isolate one coarse output. A near-zero GRU update gate and zero recurrent
    # weights make its forward direction tanh(input), an analytical reference.
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
        branch = model._coarse[branch_index]
        branch["projection"][0].weight.fill_(1)
        branch["gru"].weight_ih_l0[2, 0] = 1
        branch["gru"].bias_ih_l0[1] = -100
        model._fc_out._fc_out.weight[0, 2 * (branch_index + 1)] = 1
    values = torch.arange(1, 26, dtype=torch.float32).view(1, 25, 1) / 100
    expected = torch.tensor(maxima).tanh()
    torch.testing.assert_close(model(values)[0, :, 0], expected, atol=1e-7, rtol=1e-6)
