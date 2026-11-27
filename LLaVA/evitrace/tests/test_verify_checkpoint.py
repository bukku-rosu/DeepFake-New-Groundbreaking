"""
evitrace/tests/test_verify_checkpoint.py
─────────────────────────────────────────
Unit tests for the Phase 0 verification helpers.

These tests are CPU-only and require NO checkpoint — they test the helper
classes and logic (FAFFHook, CPM pattern-match) using small mock modules.

Run from LLaVA/:
    python -m pytest evitrace/tests/test_verify_checkpoint.py -v
"""

import sys
import os

import pytest
import torch
import torch.nn as nn

# ── make evitrace importable without installing the package ──────────────────
_TESTS_DIR  = os.path.dirname(os.path.abspath(__file__))
_EVITRACE   = os.path.dirname(_TESTS_DIR)      # …/LLaVA/evitrace
_LLAVA_ROOT = os.path.dirname(_EVITRACE)       # …/LLaVA
for p in [_EVITRACE, _LLAVA_ROOT]:
    if p not in sys.path:
        sys.path.insert(0, p)

# Import the private helpers directly (they don't need a real model)
from evitrace.verify_checkpoint import _FAFFHook


# ────────────────────────────────────────────────────────────────────────────
# Test _FAFFHook
# ────────────────────────────────────────────────────────────────────────────

class _DummyModule(nn.Module):
    """Toy module that just returns its input scaled by 2."""
    def forward(self, x):
        return x * 2.0


class TestFAFFHook:

    def test_hook_fires_and_caches_output(self):
        """Hook output must equal the module's return value."""
        mod = _DummyModule()
        hook = _FAFFHook()
        hook.register(mod)

        x = torch.randn(2, 576, 5120)
        out = mod(x)

        assert hook.output is not None, "Hook did not fire"
        assert torch.allclose(hook.output, out), \
            "Cached output does not match module output"

    def test_hook_shape_passthrough(self):
        """Hook must not alter the tensor shape."""
        mod = _DummyModule()
        hook = _FAFFHook()
        hook.register(mod)

        x = torch.randn(1, 576, 5120)
        _ = mod(x)

        assert hook.output.shape == (1, 576, 5120), \
            f"Unexpected shape: {hook.output.shape}"

    def test_hook_remove_stops_caching(self):
        """After remove(), subsequent forward calls must not update the cache."""
        mod = _DummyModule()
        hook = _FAFFHook()
        hook.register(mod)

        x1 = torch.randn(1, 576, 5120)
        _ = mod(x1)
        cached_after_first = hook.output.clone()

        hook.remove()

        x2 = torch.randn(1, 576, 5120) + 999.0   # obviously different
        _ = mod(x2)

        # cache must still hold x1's output
        assert torch.allclose(hook.output, cached_after_first), \
            "Hook continued firing after remove()"

    def test_hook_does_not_break_gradient_flow(self):
        """The hook must not detach the output — gradients should flow."""
        mod = nn.Linear(16, 16)
        hook = _FAFFHook()
        hook.register(mod)

        x = torch.randn(2, 16, requires_grad=True)
        out = mod(x)
        loss = out.sum()
        loss.backward()

        assert x.grad is not None, "Gradient did not flow through hooked module"

    def test_multiple_hook_registrations_are_independent(self):
        """Two hooks on two different modules must each cache their own output."""
        mod_a = _DummyModule()
        mod_b = nn.Linear(8, 8, bias=False)

        hook_a = _FAFFHook()
        hook_b = _FAFFHook()
        hook_a.register(mod_a)
        hook_b.register(mod_b)

        x_a = torch.randn(1, 4, 8)
        x_b = torch.randn(3, 8)
        _ = mod_a(x_a)
        _ = mod_b(x_b)

        assert hook_a.output.shape == (1, 4, 8)
        assert hook_b.output.shape == (3, 8)
        assert not torch.allclose(hook_a.output.flatten(), hook_b.output.flatten()), \
            "Hook_a and hook_b cached the same tensor — something is wrong"


# ────────────────────────────────────────────────────────────────────────────
# Test CPM anchor detection logic (pure tensor logic, no tokenizer needed)
# ────────────────────────────────────────────────────────────────────────────

class TestCPMAnchorDetection:
    """
    Re-tests the pattern-matching logic from llava_trainer.py:267-300
    (replicated inside verify_checkpoint.py) using synthetic token sequences.
    """

    # Anchor: <CONCLUSION> This image is
    ANCHOR = torch.tensor([6007, 6154, 3308, 2725, 29958, 910, 1967, 338])

    def _simulate_match_scan(self, output_ids: torch.Tensor):
        """Mirrors the CPM match-scan from llava_trainer.py."""
        start_ids = self.ANCHOR
        pattern_len = start_ids.size(0)
        match_indices = torch.full(
            (output_ids.size(0),), -1, dtype=torch.long
        )
        for i in range(output_ids.size(1) - pattern_len + 1):
            window = output_ids[:, i : i + pattern_len]
            match = (window == start_ids.unsqueeze(0)).all(dim=1)
            match_indices = torch.where(
                (match_indices == -1) & match, i + pattern_len, match_indices
            )
        return match_indices

    def test_anchor_found_at_correct_position(self):
        """When anchor is embedded at position 5, match_index should be 5+8=13."""
        T = 50
        ids = torch.zeros(1, T, dtype=torch.long)
        pos = 5
        ids[0, pos : pos + 8] = self.ANCHOR
        match_indices = self._simulate_match_scan(ids)
        assert match_indices[0].item() == pos + 8, \
            f"Expected {pos+8}, got {match_indices[0].item()}"

    def test_anchor_not_found_returns_minus_one(self):
        """If anchor is absent, match_index == -1."""
        T = 50
        ids = torch.zeros(1, T, dtype=torch.long)
        match_indices = self._simulate_match_scan(ids)
        assert match_indices[0].item() == -1

    def test_first_occurrence_wins(self):
        """When anchor appears twice, first occurrence position is returned."""
        T = 100
        ids = torch.zeros(1, T, dtype=torch.long)
        ids[0, 3  : 3  + 8] = self.ANCHOR   # first occurrence at pos 3
        ids[0, 60 : 60 + 8] = self.ANCHOR   # second occurrence at pos 60
        match_indices = self._simulate_match_scan(ids)
        assert match_indices[0].item() == 3 + 8

    def test_batch_independent_detection(self):
        """Each batch element should get its own match index."""
        T = 50
        ids = torch.zeros(2, T, dtype=torch.long)
        ids[0, 2 : 2 + 8] = self.ANCHOR   # row 0: anchor at 2
        # row 1: no anchor
        match_indices = self._simulate_match_scan(ids)
        assert match_indices[0].item() == 2 + 8
        assert match_indices[1].item() == -1

    def test_anchor_at_boundary(self):
        """Anchor occupying the last 8 tokens should still be found."""
        T = 20
        ids = torch.zeros(1, T, dtype=torch.long)
        pos = T - 8
        ids[0, pos:] = self.ANCHOR
        match_indices = self._simulate_match_scan(ids)
        assert match_indices[0].item() == pos + 8


# ────────────────────────────────────────────────────────────────────────────
# Dimension / shape sanity checks
# ────────────────────────────────────────────────────────────────────────────

class TestFAFFDimensions:

    @pytest.mark.parametrize("B,L,D", [
        (1, 576, 5120),   # standard FakeReasoning config
        (2, 576, 5120),   # batch size 2
        (4, 576, 5120),   # batch size 4
    ])
    def test_expected_faff_shape(self, B, L, D):
        """Verify that the expected shape constants are self-consistent."""
        expected_L = 576   # 24×24 patches for CLIP ViT-L/14 at 336px input
        expected_D = 5120  # LLaMA-13B hidden dim
        assert L == expected_L
        assert D == expected_D

    def test_patch_grid_math(self):
        """CLIP ViT-L/14: image_size=336, patch_size=14 → 24×24 = 576 patches."""
        image_size = 336
        patch_size = 14
        num_patches = (image_size // patch_size) ** 2
        assert num_patches == 576, f"Expected 576, got {num_patches}"
