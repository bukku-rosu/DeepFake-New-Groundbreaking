"""
evitrace/tests/test_faithfulness_loss.py
─────────────────────────────────────────
Unit tests for Phase 3 — faithfulness_loss.py

All tests are CPU-only and require NO checkpoint.
run_cpm_on_modified_F is tested via a small mock model.

Run from LLaVA/:
    python -m pytest evitrace/tests/test_faithfulness_loss.py -v
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, Tuple
from unittest.mock import MagicMock, patch

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F_fn

# ── importability ─────────────────────────────────────────────────────────
_TESTS_DIR  = Path(__file__).parent
_EVITRACE   = _TESTS_DIR.parent
_LLAVA_ROOT = _EVITRACE.parent
for p in [str(_EVITRACE), str(_LLAVA_ROOT)]:
    if p not in sys.path:
        sys.path.insert(0, p)

from evitrace.faithfulness_loss import (
    _CPM_ANCHOR,
    build_soft_mask,
    _find_cpm_positions,
    extract_pf_from_logits,
    _necessity_loss,
    _sufficiency_loss,
    counterfactual_faithfulness_loss,
)


# ════════════════════════════════════════════════════════════════════════════
# Shared fixtures
# ════════════════════════════════════════════════════════════════════════════

B, L, D = 3, 576, 64   # small D for unit tests
A = 10
K = 10


def make_m_a(b=B, a=A, l=L, requires_grad=False) -> torch.Tensor:
    """Random m_a ∈ [0,1]."""
    t = torch.rand(b, a, l)
    if requires_grad:
        t.requires_grad_(True)
    return t


def make_y_att(b=B, a=A, pattern: str = "fake") -> torch.Tensor:
    """
    'fake': first 5 ones, last 5 zeros.
    'real': first 5 zeros, last 5 ones.
    'mixed': random.
    """
    if pattern == "fake":
        y = torch.zeros(b, a)
        y[:, :5] = 1.0
        return y
    elif pattern == "real":
        y = torch.zeros(b, a)
        y[:, 5:] = 1.0
        return y
    return (torch.rand(b, a) > 0.5).float()


def make_forgery_labels(b=B, pattern="all_fake") -> torch.Tensor:
    if pattern == "all_fake":
        return torch.ones(b, dtype=torch.long)
    if pattern == "all_real":
        return torch.zeros(b, dtype=torch.long)
    # mixed: first half fake, rest real
    t = torch.zeros(b, dtype=torch.long)
    t[: b // 2] = 1
    return t


def make_F(b=B, l=L, d=D) -> torch.Tensor:
    return torch.randn(b, l, d)


def make_p_f(b=B, all_valid=True) -> torch.Tensor:
    if all_valid:
        return torch.rand(b)
    t = torch.rand(b)
    t[0] = float("nan")
    return t


# ════════════════════════════════════════════════════════════════════════════
# build_soft_mask
# ════════════════════════════════════════════════════════════════════════════

class TestBuildSoftMask:

    def test_output_shape(self):
        m_a = make_m_a()
        y_att = make_y_att()
        fl = make_forgery_labels()
        m = build_soft_mask(m_a, y_att, fl)
        assert m.shape == (B, L, 1), f"Expected [{B},{L},1], got {list(m.shape)}"

    def test_values_in_0_1_for_fake(self):
        m_a = make_m_a()
        y_att = make_y_att(pattern="fake")
        fl = make_forgery_labels(pattern="all_fake")
        m = build_soft_mask(m_a, y_att, fl)
        assert m.min().item() >= -1e-6
        assert m.max().item() <= 1.0 + 1e-6

    def test_real_images_produce_zero_mask(self):
        m_a = make_m_a()
        y_att = make_y_att(pattern="real")
        fl = make_forgery_labels(pattern="all_real")
        m = build_soft_mask(m_a, y_att, fl)
        assert m.abs().sum().item() == 0.0, \
            "Real images should produce all-zero mask"

    def test_mixed_batch_real_rows_are_zero(self):
        b = 4
        m_a = make_m_a(b=b)
        y_att = make_y_att(b=b, pattern="fake")
        fl = make_forgery_labels(b=b, pattern="mixed")
        m = build_soft_mask(m_a, y_att, fl)
        for i in range(b):
            if fl[i].item() == 0:  # real
                assert m[i].abs().sum().item() == 0.0, \
                    f"Real image at index {i} has non-zero mask"

    def test_all_zero_y_att_produces_zero_mask(self):
        """If no attributes are active, weighted sum = 0."""
        m_a = make_m_a()
        y_att = torch.zeros(B, A)
        fl = make_forgery_labels(pattern="all_fake")
        m = build_soft_mask(m_a, y_att, fl)
        # w_sum is clamped at 1e-6, so result = 0 / 1e-6 = 0
        assert m.abs().sum().item() < 1e-3

    def test_only_forgery_attrs_used(self):
        """
        Authentic attributes (indices 5-9) must NOT influence the mask even
        if y_att[5:] = 1.
        """
        m_a_a = torch.zeros(1, A, L)
        m_a_b = torch.zeros(1, A, L)
        # Set only authentic attribute maps to 1 on m_a_a
        m_a_a[:, 5:, :] = 1.0
        # Set a forgery attribute map on m_a_b
        m_a_b[:, 0, :] = 1.0

        y_att = torch.zeros(1, A)
        y_att[:, 5] = 1.0   # only authentic attribute active
        fl = torch.ones(1, dtype=torch.long)

        m_a_case = build_soft_mask(m_a_a, y_att, fl)
        # y_att[:, :5] = 0 so weighted sum of forgery maps = 0 → mask = 0
        assert m_a_case.abs().sum().item() < 1e-5


# ════════════════════════════════════════════════════════════════════════════
# _find_cpm_positions
# ════════════════════════════════════════════════════════════════════════════

class TestFindCPMPositions:

    ANCHOR = torch.tensor(_CPM_ANCHOR)

    def _make_ids_with_anchor(self, pos: int, T: int = 60, B: int = 1):
        ids = torch.zeros(B, T, dtype=torch.long)
        ids[0, pos : pos + 8] = self.ANCHOR
        return ids

    def test_anchor_found(self):
        ids = self._make_ids_with_anchor(pos=10)
        mi = _find_cpm_positions(ids, torch.device("cpu"))
        assert mi[0].item() == 18   # 10 + 8

    def test_anchor_not_found(self):
        ids = torch.zeros(1, 50, dtype=torch.long)
        mi = _find_cpm_positions(ids, torch.device("cpu"))
        assert mi[0].item() == -1

    def test_first_occurrence_wins(self):
        ids = torch.zeros(1, 80, dtype=torch.long)
        ids[0, 5  : 5  + 8] = self.ANCHOR
        ids[0, 50 : 50 + 8] = self.ANCHOR
        mi = _find_cpm_positions(ids, torch.device("cpu"))
        assert mi[0].item() == 5 + 8

    def test_batch_independent(self):
        ids = torch.zeros(2, 60, dtype=torch.long)
        ids[0, 3 : 3 + 8] = self.ANCHOR   # row 0: found
        # row 1: no anchor
        mi = _find_cpm_positions(ids, torch.device("cpu"))
        assert mi[0].item() == 3 + 8
        assert mi[1].item() == -1


# ════════════════════════════════════════════════════════════════════════════
# extract_pf_from_logits (using a stub tokenizer)
# ════════════════════════════════════════════════════════════════════════════

class _StubTokenizer:
    """Minimal tokenizer stub that returns fixed ids for 'real' and 'fake'."""
    _fake_id = 25713
    _real_id = 1855

    def tokenize(self, text: str):
        return [text]

    def convert_tokens_to_ids(self, tokens):
        mapping = {"fake": self._fake_id, "real": self._real_id}
        return mapping.get(tokens[0], 0)


class TestExtractPf:

    _ANCHOR = torch.tensor(_CPM_ANCHOR)

    def _make_logits_with_anchor(self, B: int, T: int, V: int,
                                  fake_score: float, real_score: float,
                                  anchor_pos: int = 5):
        """
        Logits where token ids are set via argmax so that:
          - rows 0..B-1 contain the CPM anchor starting at anchor_pos
          - at anchor_pos+8, the fake/real logits are set
        """
        logits = torch.zeros(B, T, V)
        # Embed anchor tokens
        for i, tid in enumerate(self._ANCHOR.tolist()):
            logits[:, anchor_pos + i, tid] = 100.0

        # Set fake/real logits at position after anchor
        pred_pos = anchor_pos + 8
        logits[:, pred_pos, _StubTokenizer._fake_id] = fake_score
        logits[:, pred_pos, _StubTokenizer._real_id] = real_score
        return logits

    def test_p_f_shape(self):
        logits = self._make_logits_with_anchor(B=2, T=60, V=32000,
                                               fake_score=5.0, real_score=1.0)
        _, p_f = extract_pf_from_logits(logits, _StubTokenizer())
        assert p_f.shape == (2,)

    def test_p_f_in_0_1(self):
        logits = self._make_logits_with_anchor(B=2, T=60, V=32000,
                                               fake_score=3.0, real_score=1.0)
        _, p_f = extract_pf_from_logits(logits, _StubTokenizer())
        valid = ~torch.isnan(p_f)
        assert (p_f[valid] >= 0.0).all()
        assert (p_f[valid] <= 1.0).all()

    def test_high_fake_score_gives_high_pf(self):
        logits = self._make_logits_with_anchor(B=1, T=60, V=32000,
                                               fake_score=10.0, real_score=0.0)
        _, p_f = extract_pf_from_logits(logits, _StubTokenizer())
        assert p_f[0].item() > 0.9

    def test_high_real_score_gives_low_pf(self):
        logits = self._make_logits_with_anchor(B=1, T=60, V=32000,
                                               fake_score=0.0, real_score=10.0)
        _, p_f = extract_pf_from_logits(logits, _StubTokenizer())
        assert p_f[0].item() < 0.1

    def test_missing_anchor_gives_nan(self):
        logits = torch.zeros(1, 50, 32000)
        _, p_f = extract_pf_from_logits(logits, _StubTokenizer())
        assert torch.isnan(p_f[0])


# ════════════════════════════════════════════════════════════════════════════
# _necessity_loss
# ════════════════════════════════════════════════════════════════════════════

class TestNecessityLoss:

    def test_zero_when_sufficient_drop(self):
        """p_f drops by more than delta → L_nec = 0."""
        delta = 0.1
        p_orig = torch.tensor([0.9])
        p_nec  = torch.tensor([0.5])   # drop = 0.4 > delta
        valid  = torch.tensor([True])
        loss   = _necessity_loss(p_orig, p_nec, valid, delta)
        assert loss.item() < 1e-6

    def test_positive_when_insufficient_drop(self):
        """p_f barely drops → L_nec > 0."""
        delta = 0.3
        p_orig = torch.tensor([0.9])
        p_nec  = torch.tensor([0.85])  # drop = 0.05 < delta
        valid  = torch.tensor([True])
        loss   = _necessity_loss(p_orig, p_nec, valid, delta)
        assert loss.item() > 0.0

    def test_exact_delta_gives_zero(self):
        delta = 0.2
        p_orig = torch.tensor([0.8])
        p_nec  = torch.tensor([0.6])   # drop = 0.2 == delta → hinge = 0
        valid  = torch.tensor([True])
        loss   = _necessity_loss(p_orig, p_nec, valid, delta)
        assert abs(loss.item()) < 1e-5

    def test_non_negative(self):
        """L_nec must always be >= 0 (hinge)."""
        for _ in range(50):
            p_orig = torch.rand(4)
            p_nec  = torch.rand(4)
            valid  = torch.ones(4, dtype=torch.bool)
            loss   = _necessity_loss(p_orig, p_nec, valid, delta=0.1)
            assert loss.item() >= -1e-6

    def test_zero_valid_mask_returns_zero(self):
        p = torch.rand(3)
        valid = torch.zeros(3, dtype=torch.bool)
        loss = _necessity_loss(p, p, valid, delta=0.1)
        assert loss.item() == 0.0

    def test_batch_average(self):
        """Loss should be average over valid rows, not sum."""
        delta = 0.3
        p_orig = torch.tensor([0.9, 0.9])
        p_nec  = torch.tensor([0.85, 0.85])   # both have same hinge
        valid  = torch.ones(2, dtype=torch.bool)
        loss1  = _necessity_loss(p_orig[:1], p_nec[:1], valid[:1], delta)
        loss2  = _necessity_loss(p_orig,     p_nec,     valid,     delta)
        # Both should give same value since both rows are identical
        assert abs(loss1.item() - loss2.item()) < 1e-5


# ════════════════════════════════════════════════════════════════════════════
# _sufficiency_loss
# ════════════════════════════════════════════════════════════════════════════

class TestSufficiencyLoss:

    def test_zero_when_p_f_preserved(self):
        p_orig = torch.tensor([0.8])
        p_suf  = torch.tensor([0.8])
        valid  = torch.tensor([True])
        loss   = _sufficiency_loss(p_orig, p_suf, valid)
        assert abs(loss.item()) < 1e-6

    def test_positive_when_p_f_changes(self):
        p_orig = torch.tensor([0.8])
        p_suf  = torch.tensor([0.3])
        valid  = torch.tensor([True])
        loss   = _sufficiency_loss(p_orig, p_suf, valid)
        assert abs(loss.item() - 0.5) < 1e-5

    def test_non_negative(self):
        for _ in range(50):
            p_orig = torch.rand(4)
            p_suf  = torch.rand(4)
            valid  = torch.ones(4, dtype=torch.bool)
            loss   = _sufficiency_loss(p_orig, p_suf, valid)
            assert loss.item() >= -1e-6

    def test_symmetry(self):
        """Loss should be the same whether p_f goes up or down by the same amount."""
        p_orig = torch.tensor([0.5, 0.5])
        p_up   = torch.tensor([0.7, 0.3])   # up by 0.2
        p_down = torch.tensor([0.3, 0.7])   # down by 0.2
        valid  = torch.ones(2, dtype=torch.bool)
        l_up   = _sufficiency_loss(p_orig, p_up,   valid)
        l_down = _sufficiency_loss(p_orig, p_down, valid)
        assert abs(l_up.item() - l_down.item()) < 1e-5

    def test_zero_valid_returns_zero(self):
        p = torch.rand(3)
        valid = torch.zeros(3, dtype=torch.bool)
        loss = _sufficiency_loss(p, p, valid)
        assert loss.item() == 0.0


# ════════════════════════════════════════════════════════════════════════════
# counterfactual_faithfulness_loss — integration with mock model
# ════════════════════════════════════════════════════════════════════════════

class _MockModel(nn.Module):
    """
    Minimal model stub that:
    - Has embed_tokens (nn.Embedding)
    - Has get_model() returning self
    - Returns pre-set logits from forward()
    Used to test counterfactual_faithfulness_loss without a real checkpoint.
    """

    def __init__(self, V: int = 32000, T: int = 60, B: int = B):
        super().__init__()
        self._V = V
        self._T = T
        self._B = B
        self.embed_tokens = nn.Embedding(V, D)
        # Logits that contain the CPM anchor so p_f can be extracted
        self._logits: torch.Tensor | None = None

    def get_model(self):
        return self

    def set_response_logits(self, fake_score: float, real_score: float,
                             anchor_pos: int = 5):
        """Pre-configure the logits this mock will return."""
        logits = torch.zeros(self._B, self._T, self._V)
        anchor = torch.tensor(_CPM_ANCHOR)
        for i, tid in enumerate(anchor.tolist()):
            logits[:, anchor_pos + i, tid] = 100.0
        pred_pos = anchor_pos + len(_CPM_ANCHOR)
        logits[:, pred_pos, _StubTokenizer._fake_id] = fake_score
        logits[:, pred_pos, _StubTokenizer._real_id] = real_score
        self._logits = logits

    def forward(self, input_ids=None, attention_mask=None,
                inputs_embeds=None, labels=None,
                use_cache=False, return_dict=True):
        from types import SimpleNamespace
        logits = self._logits if self._logits is not None else \
            torch.zeros(self._B, self._T, self._V)
        return SimpleNamespace(logits=logits, loss=None)


def _make_inputs(b=B, T=30) -> dict:
    from llava.constants import IMAGE_TOKEN_INDEX
    # Place exactly L=576 image tokens at positions 1..576
    # (for unit test, use L=5 to avoid huge tensors)
    ids = torch.zeros(b, T, dtype=torch.long)
    # Mark first 5 positions as image tokens
    ids[:, 1:6] = IMAGE_TOKEN_INDEX
    return {"input_ids": ids, "attention_mask": torch.ones(b, T)}


class TestCounterfactualFaithfulnessLoss:

    def _make_model(self, fake_score=5.0, real_score=1.0) -> _MockModel:
        m = _MockModel(B=B, T=60)
        m.set_response_logits(fake_score=fake_score, real_score=real_score)
        return m

    def test_returns_three_scalars(self):
        model = self._make_model()
        F_in  = make_F(d=D)
        m_a   = make_m_a(requires_grad=False)
        y_att = make_y_att(pattern="fake")
        fl    = make_forgery_labels()
        p_f   = make_p_f()
        inputs = _make_inputs()

        L_faith, L_nec, L_suf = counterfactual_faithfulness_loss(
            model=model, F=F_in, m_a=m_a, y_att=y_att,
            forgery_labels=fl, inputs=inputs, p_f_orig=p_f,
            tokenizer=_StubTokenizer(), delta=0.1,
        )
        for name, t in [("L_faith", L_faith), ("L_nec", L_nec), ("L_suf", L_suf)]:
            assert t.shape == (), f"{name} should be scalar"

    def test_all_losses_non_negative(self):
        model  = self._make_model()
        F_in   = make_F(d=D)
        m_a    = make_m_a()
        y_att  = make_y_att(pattern="fake")
        fl     = make_forgery_labels()
        p_f    = make_p_f()
        inputs = _make_inputs()

        L_faith, L_nec, L_suf = counterfactual_faithfulness_loss(
            model=model, F=F_in, m_a=m_a, y_att=y_att,
            forgery_labels=fl, inputs=inputs, p_f_orig=p_f,
            tokenizer=_StubTokenizer(), delta=0.1,
        )
        assert L_faith.item() >= -1e-6
        assert L_nec.item()   >= -1e-6
        assert L_suf.item()   >= -1e-6

    def test_l_faith_equals_l_nec_plus_l_suf(self):
        model  = self._make_model()
        F_in   = make_F(d=D)
        m_a    = make_m_a()
        y_att  = make_y_att(pattern="fake")
        fl     = make_forgery_labels()
        p_f    = make_p_f()
        inputs = _make_inputs()

        L_faith, L_nec, L_suf = counterfactual_faithfulness_loss(
            model=model, F=F_in, m_a=m_a, y_att=y_att,
            forgery_labels=fl, inputs=inputs, p_f_orig=p_f,
            tokenizer=_StubTokenizer(), delta=0.1,
        )
        assert abs(L_faith.item() - (L_nec + L_suf).item()) < 1e-5

    def test_all_real_batch_returns_zeros(self):
        """No fake images → all losses = 0."""
        model  = self._make_model()
        F_in   = make_F(d=D)
        m_a    = make_m_a()
        y_att  = make_y_att(pattern="real")
        fl     = make_forgery_labels(pattern="all_real")
        p_f    = make_p_f()
        inputs = _make_inputs()

        L_faith, L_nec, L_suf = counterfactual_faithfulness_loss(
            model=model, F=F_in, m_a=m_a, y_att=y_att,
            forgery_labels=fl, inputs=inputs, p_f_orig=p_f,
            tokenizer=_StubTokenizer(), delta=0.1,
        )
        assert L_faith.item() == 0.0
        assert L_nec.item()   == 0.0
        assert L_suf.item()   == 0.0

    def test_finite_outputs(self):
        """No NaN/Inf regardless of random inputs."""
        model  = self._make_model()
        for _ in range(5):
            F_in   = make_F(d=D)
            m_a    = make_m_a()
            y_att  = make_y_att()
            fl     = make_forgery_labels(pattern="mixed")
            p_f    = make_p_f()
            inputs = _make_inputs()

            L_faith, L_nec, L_suf = counterfactual_faithfulness_loss(
                model=model, F=F_in, m_a=m_a, y_att=y_att,
                forgery_labels=fl, inputs=inputs, p_f_orig=p_f,
                tokenizer=_StubTokenizer(), delta=0.1,
            )
            assert torch.isfinite(L_faith), f"L_faith is NaN/Inf"
            assert torch.isfinite(L_nec),   f"L_nec is NaN/Inf"
            assert torch.isfinite(L_suf),   f"L_suf is NaN/Inf"

    def test_nan_pf_orig_excluded_gracefully(self):
        """NaN in p_f_orig (anchor not found) must not propagate to loss."""
        model  = self._make_model()
        F_in   = make_F(d=D)
        m_a    = make_m_a()
        y_att  = make_y_att(pattern="fake")
        fl     = make_forgery_labels(pattern="all_fake")
        p_f    = make_p_f(all_valid=False)   # contains NaN
        inputs = _make_inputs()

        L_faith, L_nec, L_suf = counterfactual_faithfulness_loss(
            model=model, F=F_in, m_a=m_a, y_att=y_att,
            forgery_labels=fl, inputs=inputs, p_f_orig=p_f,
            tokenizer=_StubTokenizer(), delta=0.1,
        )
        assert torch.isfinite(L_faith)
        assert torch.isfinite(L_nec)
        assert torch.isfinite(L_suf)
