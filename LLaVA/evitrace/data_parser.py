"""
evitrace/data_parser.py
───────────────────────
Phase 1 — MMFR Attribute Tag Parser

Parses the expert-accepted MMFR raw per-attribute JSON annotations
(e.g., ``diffusiondb_reasoning.json``, ``laion_reasoning.json``) into
10-dimensional multi-label binary vectors ``y_att`` and provides drop-in
dataset / collator subclasses that extend the existing FakeReasoning classes
without modifying them.

Attribute index layout
──────────────────────
Indices 0–4  : forgery attributes (present in FAKE images)
Indices 5–9  : authentic attributes (present in REAL images)

  0  Inconsistent Lighting and Shadows   ↔  5  Consistent Lighting and Shadows
  1  Irregular Image Edges               ↔  6  Smooth and Natural Image Edges
  2  Anomalous Image Texture             ↔  7  Natural and Consistent Image Texture
  3  Low Image Quality                   ↔  8  High Image Quality
  4  Semantic Irrationality              ↔  9  Semantic Rationality

These strings match exactly the keys used in ``output_control.py`` so that
the same annotation files work for both the original FakeReasoning training
pipeline and the new EviTrace pipeline.

Public API
──────────
  FORGERY_ATTRIBUTES   : list[str]  — 5 forgery-side attribute names (indices 0–4)
  AUTHENTIC_ATTRIBUTES : list[str]  — 5 authentic-side attribute names (indices 5–9)
  ALL_ATTRIBUTES       : list[str]  — concatenation, len=10

  parse_attribute_tags(json_path)       -> Dict[str, Tensor[10]]
  build_attribute_cache(json_paths, output_path) -> None

  EviTraceLazySupervisedDataset         — Dataset subclass
  EviTraceDataCollator                  — Collator subclass

No existing files are modified.
"""

from __future__ import annotations

import json
import os
import sys
import logging
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import torch
from torch import Tensor

# ── make llava importable when this module is used directly ─────────────────
_HERE = Path(__file__).parent
_LLAVA_ROOT = _HERE.parent
if str(_LLAVA_ROOT) not in sys.path:
    sys.path.insert(0, str(_LLAVA_ROOT))

from llava.train.train import LazySupervisedDataset, DataCollatorForSupervisedDataset

logger = logging.getLogger(__name__)


# ════════════════════════════════════════════════════════════════════════════
# Attribute Definitions
# ════════════════════════════════════════════════════════════════════════════

FORGERY_ATTRIBUTES: List[str] = [
    "Inconsistent Lighting and Shadows",   # index 0
    "Irregular Image Edges",               # index 1
    "Anomalous Image Texture",             # index 2
    "Low Image Quality",                   # index 3
    "Semantic Irrationality",              # index 4
]

AUTHENTIC_ATTRIBUTES: List[str] = [
    "Consistent Lighting and Shadows",     # index 5
    "Smooth and Natural Image Edges",      # index 6
    "Natural and Consistent Image Texture",# index 7
    "High Image Quality",                  # index 8
    "Semantic Rationality",               # index 9
]

ALL_ATTRIBUTES: List[str] = FORGERY_ATTRIBUTES + AUTHENTIC_ATTRIBUTES  # len == 10

# Fast lookup: attribute name → index in the 10-dim vector
_ATTR_TO_IDX: Dict[str, int] = {name: i for i, name in enumerate(ALL_ATTRIBUTES)}

NUM_ATTRIBUTES: int = 10


# ════════════════════════════════════════════════════════════════════════════
# Core parsing logic
# ════════════════════════════════════════════════════════════════════════════

def _image_is_fake(image_id: str) -> Optional[bool]:
    """
    Infer image polarity from the image filename convention used by MMFR.

    Convention (from eval.py):
        "0_real" in image_name  →  real
        "1_fake" in image_name  →  fake

    For training-set files the convention is different — the JSON key is the
    raw filename (e.g., ``part-000001/0a3c75bb.png``).  In that case polarity
    is determined by which attribute keys are present in the annotation dict
    (forgery attrs → fake; authentic attrs → real).

    Returns True (fake), False (real), or None (unknown — polarity will be
    inferred from annotation keys).
    """
    if "1_fake" in image_id:
        return True
    if "0_real" in image_id:
        return False
    return None   # training-set files — infer from attribute keys


def _build_y_att(annotation: Dict[str, Optional[str]]) -> Tensor:
    """
    Convert one image's annotation dict to a FloatTensor of shape [10].

    ``annotation`` is a dict of ``{attribute_name: description_or_null}``.
    Present (non-null) → 1.0, absent (null) → 0.0.

    The polarity (fake-side vs real-side) is inferred from which attribute
    names appear as keys.  MMFR guarantees that:
      - Fake images have only FORGERY_ATTRIBUTES as keys.
      - Real images have only AUTHENTIC_ATTRIBUTES as keys.
    """
    y = torch.zeros(NUM_ATTRIBUTES, dtype=torch.float32)
    for attr_name, value in annotation.items():
        if attr_name in _ATTR_TO_IDX:
            idx = _ATTR_TO_IDX[attr_name]
            y[idx] = 1.0 if value is not None else 0.0
    return y


def parse_attribute_tags(json_path: str) -> Dict[str, Tensor]:
    """
    Parse a single MMFR raw attribute annotation JSON file.

    Parameters
    ----------
    json_path : str
        Path to a ``*_reasoning.json`` file.  The JSON structure is::

            {
                "relative/path/image.png": {
                    "Attribute Name": "description text",
                    "Another Attribute": null,
                    ...
                },
                ...
            }

    Returns
    -------
    Dict[str, Tensor]
        ``{ image_filename: FloatTensor[10] }``

        ``image_filename`` is the raw key from the JSON (e.g.
        ``"part-000001/abc.png"`` or ``"0_real/img001.jpg"``).
        The tensor has dtype ``torch.float32``.

    Notes
    -----
    - Images with no recognised attribute keys produce ``zeros(10)``.
    - Completely missing images produce no entry (they will fall back to
      ``zeros(10)`` in the dataset).
    """
    json_path = str(json_path)
    if not os.path.isfile(json_path):
        raise FileNotFoundError(f"Attribute JSON not found: {json_path}")

    with open(json_path, "r", encoding="utf-8") as f:
        raw: Dict[str, Dict] = json.load(f)

    result: Dict[str, Tensor] = {}
    n_zero = 0

    for image_id, annotation in raw.items():
        if not isinstance(annotation, dict):
            # Unexpected format — skip silently
            logger.warning("Skipping %s: annotation is not a dict", image_id)
            continue

        y = _build_y_att(annotation)
        if y.sum() == 0:
            n_zero += 1
        result[image_id] = y

    logger.info(
        "Parsed %d images from %s  (%d with all-zero y_att)",
        len(result), json_path, n_zero,
    )
    return result


def build_attribute_cache(
    json_paths: List[str],
    output_path: str,
) -> None:
    """
    Merge multiple ``*_reasoning.json`` files into a single ``.pt`` cache.

    Parameters
    ----------
    json_paths : list[str]
        List of paths to ``*_reasoning.json`` files.
    output_path : str
        Where to save the merged cache (``torch.save`` format).
        Parent directories are created automatically.

    The cache is a plain ``Dict[str, Tensor]`` where each value is a
    ``FloatTensor[10]``.  It is designed to be loaded with ``torch.load``
    and used as a lookup table inside the dataset's ``__getitem__``.

    Example
    -------
    ::

        build_attribute_cache(
            json_paths=[
                "path/to/MMFR/diffusiondb/diffusiondb_reasoning.json",
                "path/to/MMFR/laion/laion_reasoning.json",
            ],
            output_path="path/to/att_cache.pt",
        )
    """
    merged: Dict[str, Tensor] = {}
    for jp in json_paths:
        parsed = parse_attribute_tags(jp)
        overlap = set(merged) & set(parsed)
        if overlap:
            logger.warning(
                "%d duplicate image keys found when merging %s — "
                "later file wins.", len(overlap), jp,
            )
        merged.update(parsed)

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    torch.save(merged, output_path)
    logger.info(
        "Attribute cache saved: %s  (%d images)", output_path, len(merged)
    )


# ════════════════════════════════════════════════════════════════════════════
# Dataset subclass
# ════════════════════════════════════════════════════════════════════════════

class EviTraceLazySupervisedDataset(LazySupervisedDataset):
    """
    Drop-in replacement for ``LazySupervisedDataset`` that additionally
    returns ``y_att`` (a 10-dim FloatTensor of attribute labels) in each
    ``data_dict``.

    Constructor
    -----------
    All arguments are forwarded to ``LazySupervisedDataset``.  One extra
    argument is added:

    att_cache_path : str, optional
        Path to a ``.pt`` attribute label cache produced by
        ``build_attribute_cache()``.  If ``None`` or the file does not
        exist, all ``y_att`` tensors default to ``zeros(10)`` (MIL loss
        will be zero for those samples, which is harmless).

    ``__getitem__`` contract
    ~~~~~~~~~~~~~~~~~~~~~~~~
    Returns the same dict as the parent, plus::

        data_dict["att_labels"]  : FloatTensor[10]

    The key ``image`` in ``self.list_data_dict[i]`` is used as the cache
    lookup key (same as the original dataset).
    """

    def __init__(
        self,
        data_path: str,
        tokenizer,
        data_args,
        att_cache_path: Optional[str] = None,
    ):
        super().__init__(
            data_path=data_path,
            tokenizer=tokenizer,
            data_args=data_args,
        )
        self._att_cache: Dict[str, Tensor] = {}
        self._att_cache_loaded = False

        if att_cache_path is not None:
            att_cache_path = str(att_cache_path)
            if os.path.isfile(att_cache_path):
                self._att_cache = torch.load(att_cache_path, map_location="cpu")
                self._att_cache_loaded = True
                logger.info(
                    "EviTraceLazySupervisedDataset: loaded attribute cache "
                    "from %s  (%d entries)", att_cache_path, len(self._att_cache),
                )
            else:
                logger.warning(
                    "EviTraceLazySupervisedDataset: att_cache_path not found: %s. "
                    "All y_att will be zeros.", att_cache_path,
                )

    def _lookup_att(self, image_file: str) -> Tensor:
        """
        Look up attribute labels for ``image_file``.

        Tries the full relative path first, then the basename only.
        Falls back to ``zeros(10)`` if not found.
        """
        if image_file in self._att_cache:
            return self._att_cache[image_file]
        # Try basename (handles path prefix mismatches between JSON and train JSON)
        basename = os.path.basename(image_file)
        if basename in self._att_cache:
            return self._att_cache[basename]
        # Graceful fallback
        return torch.zeros(NUM_ATTRIBUTES, dtype=torch.float32)

    def __getitem__(self, i) -> Dict:
        # Delegate entirely to parent — do NOT duplicate its logic
        data_dict = super().__getitem__(i)

        # Attach y_att
        image_file = self.list_data_dict[i].get("image", "")
        data_dict["att_labels"] = self._lookup_att(image_file)
        return data_dict


# ════════════════════════════════════════════════════════════════════════════
# Collator subclass
# ════════════════════════════════════════════════════════════════════════════

class EviTraceDataCollator(DataCollatorForSupervisedDataset):
    """
    Drop-in replacement for ``DataCollatorForSupervisedDataset`` that
    additionally stacks ``att_labels`` tensors from each sample into a
    ``[B, 10]`` batch tensor.

    ``__call__`` contract
    ~~~~~~~~~~~~~~~~~~~~~
    Returns the same dict as the parent, plus::

        batch["att_labels"]  : FloatTensor[B, 10]
    """

    def __call__(self, instances: Sequence[Dict]) -> Dict[str, torch.Tensor]:
        # Let the parent handle input_ids, labels, attention_mask, images,
        # forgery_labels, etc.
        batch = super().__call__(instances)

        # Stack att_labels; fall back to zeros if key is missing (e.g., text-only)
        att_list = [
            inst.get("att_labels", torch.zeros(NUM_ATTRIBUTES, dtype=torch.float32))
            for inst in instances
        ]
        batch["att_labels"] = torch.stack(att_list, dim=0)  # [B, 10]
        return batch


# ════════════════════════════════════════════════════════════════════════════
# CLI helper: build cache from command line
# ════════════════════════════════════════════════════════════════════════════

def _cli_build_cache():
    """
    Usage::

        python -m evitrace.data_parser build_cache \\
            --json_paths path/diffusiondb_reasoning.json path/laion_reasoning.json \\
            --output     path/att_cache.pt

    Convenience wrapper so the cache can be built without writing a script.
    """
    import argparse

    parser = argparse.ArgumentParser(
        description="Build EviTrace attribute label cache from MMFR JSON files."
    )
    sub = parser.add_subparsers(dest="cmd")

    build = sub.add_parser("build_cache", help="Merge JSON files into a .pt cache.")
    build.add_argument(
        "--json_paths", nargs="+", required=True,
        help="One or more *_reasoning.json files.",
    )
    build.add_argument(
        "--output", required=True,
        help="Output .pt file path.",
    )

    args = parser.parse_args()
    if args.cmd == "build_cache":
        logging.basicConfig(level=logging.INFO)
        build_attribute_cache(args.json_paths, args.output)
    else:
        parser.print_help()


if __name__ == "__main__":
    _cli_build_cache()
