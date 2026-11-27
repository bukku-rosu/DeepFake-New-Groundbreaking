"""
evitrace/tests/test_attribute_head.py
──────────────────────────────────────
Unit tests for Phase 2 — attribute_head.py

All tests run on CPU (or CUDA if available) and require NO checkpoint.
The AMP-safety test requires PyTorch >= 1.10 (autocast).

Run from LLaVA/:
    python -m pytest evitrace/tests/test_attribute_head.py -v
"""

from __future__ import annotations

import sys
import os
from pathlib import Path
from typing import Tuple

import pytest
import torch
import torch.nn as nn

# ── importability ────────────────────────────────────────────────────────────
_TESTS_DIR  = Path(__file__).parent
_EVITRACE   = _TESTS_DIR.parent
_LLAVA_ROOT = _EVITRACE.parent
for p in [str(_EVITRACE), str(_LLAVA_ROOT)]:
    if p not in sys.path:
        sys.path.insert(0, p)

from evitrace.attribute_head import AttributeEvidenceHead


# ════════════════════════════════════════════════════════════════════════════
# Shared fixtures
# ════════════════════════════════════════════════════════════════════════════

# Standard FakeReasoning dimensions
B, L, D = 2, 576, 5120
A = 10   # num_attributes
K = 10   # topk


def make_head(**kwargs) -> AttributeEvidenceHead:
    defaults = dict(hidden_dim=D, num_attributes=A, topk=K)
    defaults.update(kwargs)
    return AttributeEvidenceHead(**defaults)


def make_F(b=B, l=L, d=D, requires_grad=False) -> torch.Tensor:
    """Random FAFF-style token tensor."""
    return torch.randn(b, l, d, requires_grad=requires_grad)


def make_y_att(b=B, a=A, frac_ones=0.3) -> torch.Tensor:
    """Random binary y_att in {0, 1}."""
    return (torch.rand(b, a) < frac_ones).float()


# ════════════════════════════════════════════════════════════════════════════
# Construction & repr
# ════════════════════════════════════════════════════════════════════════════

class TestConstruction:

    def test_default_construction(self):
        head = make_head()
        assert isinstance(head, nn.Module)

    def test_proj_is_sequential(self):
        head = make_head()
        assert isinstance(head.proj, nn.Sequential)

    def test_proj_has_three_children(self):
        head = make_head()
        children = list(head.proj.children())
        assert len(children) == 3  # Linear, GELU, Linear

    def test_proj_first_linear_shape(self):
        head = make_head()
        lin = list(head.proj.children())[0]
        assert isinstance(lin, nn.Linear)
        assert lin.in_features  == D
        assert lin.out_features == D // 4   # bottleneck = 1280

    def test_proj_last_linear_shape(self):
        head = make_head()
        lin = list(head.proj.children())[2]
        assert isinstance(lin, nn.Linear)
        assert lin.in_features  == D // 4
        assert lin.out_features == A

    @pytest.mark.parametrize("bottleneck_ratio", [2, 4, 8])
    def test_custom_bottleneck_ratio(self, bottleneck_ratio):
        head = make_head(bottleneck_ratio=bottleneck_ratio)
        expected_bn = D // bottleneck_ratio
        lin0 = list(head.proj.children())[0]
        assert lin0.out_features == expected_bn

    def test_parameter_count_approx(self):
        """Should be ~6.57M for D=5120, A=10, ratio=4."""
        head = make_head()
        n = head.num_parameters()
        # 5120*1280 + 1280 + 1280*10 + 10 ≈ 6,566,410
        assert 6_000_000 < n < 7_000_000, f"Unexpected param count: {n}"

    def test_extra_repr_contains_key_info(self):
        head = make_head(topk=20)
        r = head.extra_repr()
        assert "5120" in r
        assert "10"   in r
        assert "20"   in r  # topk

    def test_weights_initialised_xavier(self):
        """Linear layers must NOT be all zeros after init."""
        head = make_head()
        for m in head.proj.modules():
            if isinstance(m, nn.Linear):
                assert m.weight.abs().max().item() > 0.0
                assert m.bias.abs().max().item() == 0.0  # biases init to zero


# ════════════════════════════════════════════════════════════════════════════
# forward() — output shapes
# ════════════════════════════════════════════════════════════════════════════

class TestForwardShapes:

    def test_S_a_shape(self):
        head = make_head()
        S_a, _ = head(make_F())
        assert S_a.shape == (B, A, L), f"Expected [{B},{A},{L}], got {list(S_a.shape)}"

    def test_m_a_shape(self):
        head = make_head()
        _, m_a = head(make_F())
        assert m_a.shape == (B, A, L)

    def test_S_a_and_m_a_same_shape(self):
        head = make_head()
        S_a, m_a = head(make_F())
        assert S_a.shape == m_a.shape

    @pytest.mark.parametrize("b,l,d", [
        (1, 576, 5120),
        (4, 576, 5120),
        (8, 576, 5120),
    ])
    def test_various_batch_sizes(self, b, l, d):
        head = make_head(hidden_dim=d)
        S_a, m_a = head(make_F(b=b, l=l, d=d))
        assert S_a.shape == (b, A, l)
        assert m_a.shape == (b, A, l)

    def test_small_L(self):
        """Must work for smaller L (e.g., during unit testing without real patches)."""
        head = make_head(hidden_dim=64, topk=3)
        F = torch.randn(2, 20, 64)
        S_a, m_a = head(F)
        assert S_a.shape == (2, A, 20)

    def test_S_a_unbounded(self):
        """S_a should be unbounded (raw logits — no activation)."""
        head = make_head()
        S_a, _ = head(make_F())
        # With random init, some values will be negative
        assert S_a.min().item() < 0.0

    def test_m_a_bounded_0_1(self):
        """m_a = sigmoid(S_a) must lie in [0, 1]."""
        head = make_head()
        _, m_a = head(make_F())
        assert m_a.min().item() >= 0.0 - 1e-6
        assert m_a.max().item() <= 1.0 + 1e-6

    def test_m_a_is_sigmoid_of_S_a(self):
        """m_a must equal sigmoid(S_a) exactly."""
        head = make_head()
        S_a, m_a = head(make_F())
        expected = torch.sigmoid(S_a)
        assert torch.allclose(m_a, expected, atol=1e-6)


# ════════════════════════════════════════════════════════════════════════════
# forward() — dtype and device
# ════════════════════════════════════════════════════════════════════════════

class TestForwardDtypeDevice:

    def test_output_dtype_matches_input_float32(self):
        head = make_head()
        F_in = make_F().float()
        S_a, m_a = head(F_in)
        assert S_a.dtype == torch.float32
        assert m_a.dtype == torch.float32

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_cuda_forward(self):
        head = make_head().cuda()
        F_in = make_F().cuda()
        S_a, m_a = head(F_in)
        assert S_a.device.type == "cuda"
        assert m_a.device.type == "cuda"

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_bfloat16_forward(self):
        """Module in bf16 must produce finite outputs — no NaN/Inf."""
        head = make_head().to(torch.bfloat16).cuda()
        F_in = make_F().to(torch.bfloat16).cuda()
        S_a, m_a = head(F_in)
        assert torch.isfinite(S_a).all(), "S_a has NaN/Inf under bfloat16"
        assert torch.isfinite(m_a).all(), "m_a has NaN/Inf under bfloat16"


# ════════════════════════════════════════════════════════════════════════════
# mil_loss() — correctness
# ════════════════════════════════════════════════════════════════════════════

class TestMILLoss:

    def test_returns_scalar(self):
        head = make_head()
        S_a, _ = head(make_F())
        loss = head.mil_loss(S_a, make_y_att())
        assert loss.shape == (), f"Expected scalar, got shape {loss.shape}"

    def test_loss_non_negative(self):
        """BCE loss is always >= 0."""
        head = make_head()
        for _ in range(10):
            S_a, _ = head(make_F())
            loss = head.mil_loss(S_a, make_y_att())
            assert loss.item() >= 0.0

    def test_loss_zero_when_perfectly_predicted(self):
        """
        If img_logits are very large positives and y_att=1, BCE → 0.
        If img_logits are very large negatives and y_att=0, BCE → 0.
        """
        head = make_head(hidden_dim=16, topk=2)
        # Craft S_a such that top-k mean is +50 for all attributes
        S_a = torch.full((1, A, 10), 50.0)
        y_att_ones = torch.ones(1, A)
        loss = head.mil_loss(S_a, y_att_ones)
        assert loss.item() < 0.01, f"Loss should be near 0, got {loss.item()}"

    def test_loss_high_when_wrong(self):
        """High confidence wrong predictions → high loss."""
        head = make_head(hidden_dim=16, topk=2)
        S_a = torch.full((1, A, 10), 50.0)   # predicts all-fake
        y_att_zeros = torch.zeros(1, A)        # but ground truth is all-real
        loss = head.mil_loss(S_a, y_att_zeros)
        assert loss.item() > 10.0, f"Loss should be high, got {loss.item()}"

    def test_topk_clips_to_L(self):
        """When topk > L, should not crash — min(topk, L) is used."""
        head = make_head(hidden_dim=16, topk=100)
        F_small = torch.randn(2, 5, 16)   # L=5 < topk=100
        S_a, _ = head(F_small)
        loss = head.mil_loss(S_a, make_y_att())
        assert torch.isfinite(loss)

    def test_loss_dtype_is_float32(self):
        """mil_loss must return float32 regardless of input dtype."""
        head = make_head()
        S_a, _ = head(make_F())
        y_att  = make_y_att()
        loss   = head.mil_loss(S_a, y_att)
        assert loss.dtype == torch.float32

    def test_all_zero_y_att(self):
        """All-zero y_att (image not in cache) must not cause NaN."""
        head = make_head()
        S_a, _ = head(make_F())
        y_att_zero = torch.zeros(B, A)
        loss = head.mil_loss(S_a, y_att_zero)
        assert torch.isfinite(loss), "Loss is NaN/Inf for all-zero y_att"

    def test_all_one_y_att(self):
        """All-one y_att must not cause NaN."""
        head = make_head()
        S_a, _ = head(make_F())
        y_att_one = torch.ones(B, A)
        loss = head.mil_loss(S_a, y_att_one)
        assert torch.isfinite(loss)

    @pytest.mark.parametrize("topk", [1, 5, 10, 50, 576])
    def test_various_topk_values(self, topk):
        head = make_head(topk=topk)
        S_a, _ = head(make_F())
        loss = head.mil_loss(S_a, make_y_att())
        assert torch.isfinite(loss), f"Loss is NaN/Inf for topk={topk}"


# ════════════════════════════════════════════════════════════════════════════
# AMP safety (critical for training correctness)
# ════════════════════════════════════════════════════════════════════════════

class TestAMPSafety:
    """
    Verify that neither sigmoid-before-BCE nor precision errors occur under
    torch.autocast (the standard training mode in FakeReasoning / DeepSpeed).
    """

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for autocast")
    def test_mil_loss_finite_under_bf16_autocast(self):
        head = make_head().cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            F_in = make_F().cuda()
            S_a, m_a = head(F_in)
            loss = head.mil_loss(S_a, make_y_att().cuda())
        assert torch.isfinite(loss), \
            f"mil_loss is NaN/Inf under bf16 autocast: {loss.item()}"

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for autocast")
    def test_mil_loss_finite_under_fp16_autocast(self):
        head = make_head().cuda()
        with torch.autocast("cuda", dtype=torch.float16):
            F_in = make_F().cuda()
            S_a, m_a = head(F_in)
            loss = head.mil_loss(S_a, make_y_att().cuda())
        assert torch.isfinite(loss), \
            f"mil_loss is NaN/Inf under fp16 autocast: {loss.item()}"

    def test_mil_loss_takes_raw_logits_not_sigmoid(self):
        """
        Demonstrate that passing sigmoid(S_a) instead of S_a would give a
        DIFFERENT (and potentially unstable) result — confirming our API
        correctly requires raw logits.
        """
        head = make_head(hidden_dim=32, topk=3)
        F_in = torch.randn(1, 20, 32)
        S_a, m_a = head(F_in)
        y = torch.ones(1, A) * 0.5

        loss_correct  = head.mil_loss(S_a, y)
        # Simulate wrong usage: someone passes m_a instead of S_a
        # mil_loss does NOT apply sigmoid, so this tests S_a vs m_a differ
        topk_m = torch.topk(m_a, k=3, dim=-1).values.mean(dim=-1)  # [B,A]
        loss_wrong = torch.nn.functional.binary_cross_entropy_with_logits(
            topk_m.float(), y.float()
        )
        # They should differ because m_a ∈ [0,1] while S_a is unbounded
        assert not torch.allclose(loss_correct, loss_wrong, atol=1e-3), \
            "Raw logits and sigmoid-activated logits produced the same loss — " \
            "something is wrong with the test or implementation"


# ════════════════════════════════════════════════════════════════════════════
# Gradient flow
# ════════════════════════════════════════════════════════════════════════════

class TestGradientFlow:

    def test_gradients_flow_through_proj(self):
        """L_MIL.backward() must populate gradients in proj parameters."""
        head = make_head()
        F_in = make_F(requires_grad=True)
        S_a, _ = head(F_in)
        loss = head.mil_loss(S_a, make_y_att())
        loss.backward()
        for name, param in head.named_parameters():
            assert param.grad is not None, \
                f"No gradient for {name} after backward()"
            assert param.grad.abs().max().item() > 0.0, \
                f"Zero gradient for {name} — gradient may be blocked"

    def test_gradients_flow_into_F(self):
        """Gradients must propagate back into F so they can reach CrossAttention."""
        head = make_head()
        F_in = make_F(requires_grad=True)
        S_a, _ = head(F_in)
        loss = head.mil_loss(S_a, make_y_att())
        loss.backward()
        assert F_in.grad is not None, "No gradient flowed back into F"
        assert F_in.grad.abs().max().item() > 0.0

    def test_m_a_gradients_flow_for_m3(self):
        """
        m_a is used by M3 faithfulness loss — gradients must flow through it.
        Simulate: loss = m_a.sum() (proxy for M3).
        """
        head = make_head()
        F_in = make_F(requires_grad=True)
        _, m_a = head(F_in)
        loss = m_a.sum()   # proxy M3 loss
        loss.backward()
        for name, param in head.named_parameters():
            assert param.grad is not None, \
                f"M3 proxy: no gradient for {name}"

    def test_no_gradient_leakage_to_frozen_params(self):
        """
        If we freeze the proj and only optimise F, gradients must not appear
        in proj params.
        """
        head = make_head()
        for p in head.parameters():
            p.requires_grad = False

        F_in = make_F(requires_grad=True)
        S_a, _ = head(F_in)
        loss = head.mil_loss(S_a, make_y_att())
        loss.backward()

        for name, param in head.named_parameters():
            assert param.grad is None or param.grad.abs().max().item() == 0.0, \
                f"Unexpected gradient in frozen param {name}"

        assert F_in.grad is not None, \
            "F should still receive gradients even when head is frozen"


# ════════════════════════════════════════════════════════════════════════════
# heatmap() helper
# ════════════════════════════════════════════════════════════════════════════

class TestHeatmap:

    def test_heatmap_shape(self):
        head = make_head()
        _, m_a = head(make_F())
        hm = head.heatmap(m_a, attribute_idx=0)
        assert hm.shape == (B, 24, 24)

    def test_heatmap_values_match_m_a(self):
        head = make_head()
        _, m_a = head(make_F())
        hm = head.heatmap(m_a, attribute_idx=3)
        expected = m_a[:, 3, :].reshape(B, 24, 24)
        assert torch.allclose(hm, expected)

    @pytest.mark.parametrize("attr_idx", list(range(10)))
    def test_all_attribute_indices(self, attr_idx):
        head = make_head()
        _, m_a = head(make_F())
        hm = head.heatmap(m_a, attribute_idx=attr_idx)
        assert hm.shape == (B, 24, 24)

    def test_invalid_attribute_idx_raises(self):
        head = make_head()
        _, m_a = head(make_F())
        with pytest.raises(AssertionError):
            head.heatmap(m_a, attribute_idx=10)
        with pytest.raises(AssertionError):
            head.heatmap(m_a, attribute_idx=-1)

    def test_heatmap_bounded_0_1(self):
        head = make_head()
        _, m_a = head(make_F())
        hm = head.heatmap(m_a, 0)
        assert hm.min().item() >= 0.0 - 1e-6
        assert hm.max().item() <= 1.0 + 1e-6


# ════════════════════════════════════════════════════════════════════════════
# Integration: forward → mil_loss in one shot
# ════════════════════════════════════════════════════════════════════════════

class TestEndToEnd:

    def test_forward_then_mil_loss(self):
        head = make_head()
        F_in = make_F()
        y_att = make_y_att()
        S_a, m_a = head(F_in)
        loss = head.mil_loss(S_a, y_att)
        assert torch.isfinite(loss)
        assert loss.item() >= 0.0

    def test_model_attribute_attachment_pattern(self):
        """
        Verify the intended usage: attach head to a dummy model object and
        access via model.attribute_head (mirrors train_evitrace.py).
        """
        class _DummyModel:
            pass

        model = _DummyModel()
        model.attribute_head = make_head()

        F_in = make_F()
        S_a, m_a = model.attribute_head(F_in)
        loss = model.attribute_head.mil_loss(S_a, make_y_att())
        assert torch.isfinite(loss)

    def test_backward_full_pipeline(self):
        """
        End-to-end: F (requires_grad) → forward → mil_loss → backward.
        All proj parameters and F must receive gradients.
        """
        head = make_head()
        F_in = make_F(requires_grad=True)
        S_a, _ = head(F_in)
        loss = head.mil_loss(S_a, make_y_att())
        loss.backward()

        assert F_in.grad is not None
        for name, param in head.named_parameters():
            assert param.grad is not None, f"No grad: {name}"

    def test_loss_decreases_with_gradient_step(self):
        """
        After one gradient step, L_MIL should decrease (basic sanity check
        that the optimisation signal is correct).
        """
        torch.manual_seed(42)
        head = make_head()
        opt = torch.optim.AdamW(head.parameters(), lr=1e-3)

        y_att = make_y_att()
        losses = []

        for _ in range(10):
            opt.zero_grad()
            F_in = make_F()
            S_a, _ = head(F_in)
            loss = head.mil_loss(S_a, y_att)
            loss.backward()
            opt.step()
            losses.append(loss.item())

        # Loss must decrease at least once in 10 steps
        assert min(losses) < losses[0], \
            f"Loss never decreased: {losses}"
