"""
evitrace/tests/test_data_parser.py
───────────────────────────────────
Unit tests for Phase 1 — data_parser.py

All tests are CPU-only and require NO checkpoint, NO MMFR dataset files
(temporary JSON fixtures are written inside each test using tmp_path).

Run from LLaVA/:
    python -m pytest evitrace/tests/test_data_parser.py -v
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Dict, Optional

import pytest
import torch

# ── importability ────────────────────────────────────────────────────────────
_TESTS_DIR  = Path(__file__).parent
_EVITRACE   = _TESTS_DIR.parent
_LLAVA_ROOT = _EVITRACE.parent
for p in [str(_EVITRACE), str(_LLAVA_ROOT)]:
    if p not in sys.path:
        sys.path.insert(0, p)

from evitrace.data_parser import (
    FORGERY_ATTRIBUTES,
    AUTHENTIC_ATTRIBUTES,
    ALL_ATTRIBUTES,
    NUM_ATTRIBUTES,
    _ATTR_TO_IDX,
    _build_y_att,
    parse_attribute_tags,
    build_attribute_cache,
    EviTraceDataCollator,
    NUM_ATTRIBUTES,
)


# ════════════════════════════════════════════════════════════════════════════
# Fixture helpers
# ════════════════════════════════════════════════════════════════════════════

def _write_json(path: Path, data: dict) -> str:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2))
    return str(path)


def _make_fake_annotation(present_indices=(0, 2)) -> Dict[str, Optional[str]]:
    """Return a forgery-attribute annotation with selected indices present."""
    ann = {}
    for i, attr in enumerate(FORGERY_ATTRIBUTES):
        ann[attr] = "some description" if i in present_indices else None
    return ann


def _make_real_annotation(present_indices=(0, 1, 4)) -> Dict[str, Optional[str]]:
    """Return an authentic-attribute annotation with selected indices present."""
    ann = {}
    for i, attr in enumerate(AUTHENTIC_ATTRIBUTES):
        ann[attr] = "some description" if i in present_indices else None
    return ann


# ════════════════════════════════════════════════════════════════════════════
# Constants
# ════════════════════════════════════════════════════════════════════════════

class TestConstants:

    def test_forgery_attributes_length(self):
        assert len(FORGERY_ATTRIBUTES) == 5

    def test_authentic_attributes_length(self):
        assert len(AUTHENTIC_ATTRIBUTES) == 5

    def test_all_attributes_length(self):
        assert len(ALL_ATTRIBUTES) == NUM_ATTRIBUTES == 10

    def test_no_overlap_between_forgery_and_authentic(self):
        assert set(FORGERY_ATTRIBUTES).isdisjoint(set(AUTHENTIC_ATTRIBUTES))

    def test_index_mapping_covers_all(self):
        assert len(_ATTR_TO_IDX) == NUM_ATTRIBUTES

    def test_forgery_indices_are_0_to_4(self):
        for i, attr in enumerate(FORGERY_ATTRIBUTES):
            assert _ATTR_TO_IDX[attr] == i, f"{attr} should map to index {i}"

    def test_authentic_indices_are_5_to_9(self):
        for i, attr in enumerate(AUTHENTIC_ATTRIBUTES):
            assert _ATTR_TO_IDX[attr] == i + 5, f"{attr} should map to index {i+5}"

    def test_strings_match_output_control_py(self):
        """
        These exact strings must match output_control.py so the same JSON
        files work for both pipelines.
        """
        expected_forgery = {
            "Inconsistent Lighting and Shadows",
            "Irregular Image Edges",
            "Anomalous Image Texture",
            "Low Image Quality",
            "Semantic Irrationality",
        }
        expected_authentic = {
            "Consistent Lighting and Shadows",
            "Smooth and Natural Image Edges",
            "Natural and Consistent Image Texture",
            "High Image Quality",
            "Semantic Rationality",
        }
        assert set(FORGERY_ATTRIBUTES)  == expected_forgery
        assert set(AUTHENTIC_ATTRIBUTES) == expected_authentic


# ════════════════════════════════════════════════════════════════════════════
# _build_y_att
# ════════════════════════════════════════════════════════════════════════════

class TestBuildYAtt:

    def test_output_shape_and_dtype(self):
        y = _build_y_att({})
        assert y.shape == (NUM_ATTRIBUTES,)
        assert y.dtype == torch.float32

    def test_all_zeros_for_empty_annotation(self):
        y = _build_y_att({})
        assert y.sum().item() == 0.0

    def test_all_zeros_for_null_values(self):
        ann = {attr: None for attr in FORGERY_ATTRIBUTES}
        y = _build_y_att(ann)
        assert y.sum().item() == 0.0

    def test_correct_ones_for_fake_image(self):
        """Present forgery attributes → 1 at indices 0–4."""
        present = [0, 2, 4]
        ann = {FORGERY_ATTRIBUTES[i]: "desc" if i in present else None
               for i in range(5)}
        y = _build_y_att(ann)
        for i in range(5):
            expected = 1.0 if i in present else 0.0
            assert y[i].item() == expected, f"index {i}: expected {expected}, got {y[i].item()}"
        # Authentic slots must be zero
        assert y[5:].sum().item() == 0.0

    def test_correct_ones_for_real_image(self):
        """Present authentic attributes → 1 at indices 5–9."""
        present = [0, 3]   # relative to AUTHENTIC_ATTRIBUTES
        ann = {AUTHENTIC_ATTRIBUTES[i]: "desc" if i in present else None
               for i in range(5)}
        y = _build_y_att(ann)
        for i in range(5):
            expected = 1.0 if i in present else 0.0
            assert y[5 + i].item() == expected
        # Forgery slots must be zero
        assert y[:5].sum().item() == 0.0

    def test_unknown_keys_are_ignored(self):
        ann = {"Unknown Attribute XYZ": "some text"}
        y = _build_y_att(ann)
        assert y.sum().item() == 0.0

    def test_mixed_known_and_unknown(self):
        ann = {
            FORGERY_ATTRIBUTES[1]: "desc",   # index 1
            "Random garbage key": "text",
        }
        y = _build_y_att(ann)
        assert y[1].item() == 1.0
        assert y.sum().item() == 1.0


# ════════════════════════════════════════════════════════════════════════════
# parse_attribute_tags
# ════════════════════════════════════════════════════════════════════════════

class TestParseAttributeTags:

    def test_basic_fake_image(self, tmp_path):
        """Single fake image with 2 present forgery attributes."""
        data = {
            "img_001.png": {
                FORGERY_ATTRIBUTES[0]: "lighting issue",
                FORGERY_ATTRIBUTES[2]: "blurry texture",
                FORGERY_ATTRIBUTES[1]: None,
                FORGERY_ATTRIBUTES[3]: None,
                FORGERY_ATTRIBUTES[4]: None,
            }
        }
        jp = _write_json(tmp_path / "fake.json", data)
        result = parse_attribute_tags(jp)

        assert "img_001.png" in result
        y = result["img_001.png"]
        assert y.shape == (NUM_ATTRIBUTES,)
        assert y[0].item() == 1.0   # Inconsistent Lighting
        assert y[1].item() == 0.0   # Irregular Edges (None)
        assert y[2].item() == 1.0   # Anomalous Texture
        assert y[3:].sum().item() == 0.0

    def test_basic_real_image(self, tmp_path):
        """Single real image with 3 present authentic attributes."""
        present = [0, 1, 3]
        data = {
            "img_002.jpg": {
                AUTHENTIC_ATTRIBUTES[i]: ("good" if i in present else None)
                for i in range(5)
            }
        }
        jp = _write_json(tmp_path / "real.json", data)
        result = parse_attribute_tags(jp)

        y = result["img_002.jpg"]
        assert y[:5].sum().item() == 0.0
        for i in range(5):
            expected = 1.0 if i in present else 0.0
            assert y[5 + i].item() == expected

    def test_multiple_images(self, tmp_path):
        """Multiple images in one JSON → all parsed."""
        data = {
            f"img_{k}.png": {FORGERY_ATTRIBUTES[0]: "desc"}
            for k in range(100)
        }
        jp = _write_json(tmp_path / "multi.json", data)
        result = parse_attribute_tags(jp)
        assert len(result) == 100

    def test_all_null_produces_zeros(self, tmp_path):
        data = {
            "img_null.png": {attr: None for attr in FORGERY_ATTRIBUTES}
        }
        jp = _write_json(tmp_path / "null.json", data)
        result = parse_attribute_tags(jp)
        assert result["img_null.png"].sum().item() == 0.0

    def test_missing_file_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            parse_attribute_tags(str(tmp_path / "nonexistent.json"))

    def test_returns_float32_tensors(self, tmp_path):
        data = {"img.png": {FORGERY_ATTRIBUTES[0]: "x"}}
        jp = _write_json(tmp_path / "dtype.json", data)
        result = parse_attribute_tags(jp)
        assert result["img.png"].dtype == torch.float32

    def test_values_are_zero_or_one(self, tmp_path):
        data = {
            "a.png": {attr: "desc" for attr in FORGERY_ATTRIBUTES},
            "b.png": {attr: None  for attr in FORGERY_ATTRIBUTES},
        }
        jp = _write_json(tmp_path / "binary.json", data)
        result = parse_attribute_tags(jp)
        for key, y in result.items():
            unique = y.unique().tolist()
            for v in unique:
                assert v in (0.0, 1.0), f"Non-binary value {v} in {key}"

    def test_nested_path_keys_preserved(self, tmp_path):
        """JSON keys like 'part-000001/abc.png' must be preserved verbatim."""
        key = "part-000001/abc.png"
        data = {key: {FORGERY_ATTRIBUTES[3]: "low quality"}}
        jp = _write_json(tmp_path / "nested.json", data)
        result = parse_attribute_tags(jp)
        assert key in result
        assert result[key][3].item() == 1.0

    def test_eval_set_path_convention(self, tmp_path):
        """Evaluation-set keys like '0_real/img.png' and '1_fake/img.png'."""
        data = {
            "0_real/img001.jpg": {AUTHENTIC_ATTRIBUTES[0]: "good light"},
            "1_fake/img002.jpg": {FORGERY_ATTRIBUTES[0]: "bad light"},
        }
        jp = _write_json(tmp_path / "eval.json", data)
        result = parse_attribute_tags(jp)
        assert result["0_real/img001.jpg"][5].item() == 1.0   # authentic[0] = index 5
        assert result["1_fake/img002.jpg"][0].item() == 1.0   # forgery[0] = index 0


# ════════════════════════════════════════════════════════════════════════════
# build_attribute_cache
# ════════════════════════════════════════════════════════════════════════════

class TestBuildAttributeCache:

    def test_cache_is_saved_and_loadable(self, tmp_path):
        data = {"img_a.png": {FORGERY_ATTRIBUTES[1]: "edge artifact"}}
        jp = _write_json(tmp_path / "src.json", data)
        out = str(tmp_path / "cache.pt")
        build_attribute_cache([jp], out)
        assert os.path.isfile(out)

        loaded = torch.load(out)
        assert "img_a.png" in loaded
        assert loaded["img_a.png"][1].item() == 1.0

    def test_multiple_jsons_merged(self, tmp_path):
        data_a = {"img_a.png": {FORGERY_ATTRIBUTES[0]: "x"}}
        data_b = {"img_b.png": {AUTHENTIC_ATTRIBUTES[2]: "y"}}
        jp_a = _write_json(tmp_path / "a.json", data_a)
        jp_b = _write_json(tmp_path / "b.json", data_b)
        out = str(tmp_path / "merged.pt")
        build_attribute_cache([jp_a, jp_b], out)

        loaded = torch.load(out)
        assert "img_a.png" in loaded
        assert "img_b.png" in loaded
        assert loaded["img_b.png"][7].item() == 1.0   # authentic[2] = index 7

    def test_duplicate_keys_last_wins(self, tmp_path):
        """When two JSONs have the same key, the last file's value wins."""
        key = "img_dup.png"
        data_a = {key: {FORGERY_ATTRIBUTES[0]: "first"}}
        data_b = {key: {FORGERY_ATTRIBUTES[1]: "second", FORGERY_ATTRIBUTES[0]: None}}
        jp_a = _write_json(tmp_path / "dup_a.json", data_a)
        jp_b = _write_json(tmp_path / "dup_b.json", data_b)
        out = str(tmp_path / "dup.pt")
        build_attribute_cache([jp_a, jp_b], out)
        loaded = torch.load(out)
        # jp_b processed second → forgery[1]=1, forgery[0]=0
        assert loaded[key][0].item() == 0.0
        assert loaded[key][1].item() == 1.0

    def test_parent_dirs_created(self, tmp_path):
        data = {"x.png": {}}
        jp = _write_json(tmp_path / "s.json", data)
        out = str(tmp_path / "deep" / "nested" / "cache.pt")
        build_attribute_cache([jp], out)
        assert os.path.isfile(out)


# ════════════════════════════════════════════════════════════════════════════
# EviTraceDataCollator (no Dataset/model needed — test collator only)
# ════════════════════════════════════════════════════════════════════════════

class TestEviTraceDataCollator:
    """
    Tests the collator in isolation using synthetic instance dicts that mimic
    what EviTraceLazySupervisedDataset.__getitem__ returns.
    """

    class _MinimalTokenizer:
        """Minimal stub so DataCollatorForSupervisedDataset does not crash."""
        pad_token_id = 0
        model_max_length = 512

    def _make_instance(self, att_labels=None, seq_len=10) -> dict:
        from llava.constants import IGNORE_INDEX
        ids = torch.randint(1, 100, (seq_len,))
        inst = {
            "input_ids": ids,
            "labels":    ids.clone(),
            "att_labels": (
                att_labels if att_labels is not None
                else torch.zeros(NUM_ATTRIBUTES, dtype=torch.float32)
            ),
            "forgery_label": 1,
        }
        return inst

    def test_att_labels_shape(self):
        collator = EviTraceDataCollator(tokenizer=self._MinimalTokenizer())
        B = 4
        instances = [self._make_instance() for _ in range(B)]
        batch = collator(instances)
        assert "att_labels" in batch
        assert batch["att_labels"].shape == (B, NUM_ATTRIBUTES)

    def test_att_labels_dtype(self):
        collator = EviTraceDataCollator(tokenizer=self._MinimalTokenizer())
        instances = [self._make_instance() for _ in range(2)]
        batch = collator(instances)
        assert batch["att_labels"].dtype == torch.float32

    def test_att_labels_values_preserved(self):
        y = torch.tensor([1,0,1,0,1, 0,1,0,1,0], dtype=torch.float32)
        collator = EviTraceDataCollator(tokenizer=self._MinimalTokenizer())
        instances = [self._make_instance(att_labels=y)]
        batch = collator(instances)
        assert torch.allclose(batch["att_labels"][0], y)

    def test_fallback_zeros_when_att_labels_missing(self):
        """If instance lacks 'att_labels', collator inserts zeros(10)."""
        collator = EviTraceDataCollator(tokenizer=self._MinimalTokenizer())
        inst = self._make_instance()
        del inst["att_labels"]
        batch = collator([inst])
        assert batch["att_labels"].shape == (1, NUM_ATTRIBUTES)
        assert batch["att_labels"].sum().item() == 0.0

    def test_batch_stacking_independent(self):
        y0 = torch.ones(NUM_ATTRIBUTES)
        y1 = torch.zeros(NUM_ATTRIBUTES)
        collator = EviTraceDataCollator(tokenizer=self._MinimalTokenizer())
        batch = collator([
            self._make_instance(att_labels=y0),
            self._make_instance(att_labels=y1),
        ])
        assert torch.allclose(batch["att_labels"][0], y0)
        assert torch.allclose(batch["att_labels"][1], y1)
