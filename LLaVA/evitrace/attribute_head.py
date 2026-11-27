"""
evitrace/attribute_head.py
──────────────────────────
Phase 2 — M1: Attribute Evidence Head

A lightweight side-branch module attached to the FAFF-fused patch tokens
``F`` (shape ``[B, L, D]``) produced by FakeReasoning's CrossAttention
module.  It outputs:

  * ``S_a`` — raw per-patch, per-attribute logits  ``[B, 10, L]``
  * ``m_a`` — sigmoid patch-level evidence maps     ``[B, 10, L]`` ∈ [0,1]

and provides an AMP-safe Multiple-Instance Learning loss ``L_MIL`` that
trains the head with only image-level attribute labels ``y_att`` — no pixel
masks or bounding boxes are needed.

Design constraints respected
────────────────────────────
1. ``attribute_head`` is attached to ``model`` directly
   (``model.attribute_head = AttributeEvidenceHead(...)``), NOT stored only
   on the trainer, so PyTorch's optimizer and ``save_pretrained`` / state-
   dict machinery automatically tracks its parameters.

2. ``mil_loss`` receives **raw logits** ``S_a`` — NOT ``m_a`` — and uses
   ``torch.nn.functional.binary_cross_entropy_with_logits`` which is
   numerically stable under ``bf16``/``fp16`` autocast.  Applying
   ``sigmoid`` before ``BCELoss`` would cause NaN/Inf under autocast.

3. ``m_a = sigmoid(S_a)`` is returned from ``forward()`` for two consumers:
     (a) M3 faithfulness loss (token-space soft masking)
     (b) Heatmap visualization (reshape ``m_a[b, a, :]`` to ``[24, 24]``).

4. Zero modifications to existing FakeReasoning files.

Approximate parameter count
────────────────────────────
  Linear(5120 → 1280): 5120 × 1280 + 1280 ≈ 6.56M
  Linear(1280 →   10): 1280 ×   10 +   10 ≈ 12.8K
  Total ≈ 6.57M parameters

Usage
─────
::

    # Attach once after loading the checkpoint
    model.attribute_head = AttributeEvidenceHead(
        hidden_dim=5120, num_attributes=10, topk=10
    )

    # Inside EviTraceTrainer.compute_loss():
    F    = self._faff_cache               # [B, 576, 5120]  from FAFF hook
    S_a, m_a = model.attribute_head(F)   # [B, 10, 576] each
    L_MIL = model.attribute_head.mil_loss(S_a, batch["att_labels"])
"""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class AttributeEvidenceHead(nn.Module):
    """
    Lightweight MIL attribute-evidence side-branch on FAFF patch tokens.

    Parameters
    ----------
    hidden_dim : int
        Dimension ``D`` of the FAFF output tokens.
        Must match ``model.config.hidden_size`` (5120 for LLaMA-13B).
    num_attributes : int
        Number of forgery/authentic attribute classes (10 for MMFR).
    topk : int
        Number of top patches to pool for the image-level MIL logit.
        Default ``k=10`` (≈ 1.7 % of 576 patches).
        Exposed as ``--topk_mil`` in ``train_evitrace.py``.
    bottleneck_ratio : int
        Hidden dimension of the projection bottleneck = ``hidden_dim //
        bottleneck_ratio``.  Default 4 → 5120 // 4 = 1280.
    """

    def __init__(
        self,
        hidden_dim: int = 5120,
        num_attributes: int = 10,
        topk: int = 10,
        bottleneck_ratio: int = 4,
    ) -> None:
        super().__init__()

        self.hidden_dim     = hidden_dim
        self.num_attributes = num_attributes
        self.topk           = topk

        bottleneck = hidden_dim // bottleneck_ratio  # 1280

        # Patch-level projection: maps each [D]-dim token → [num_attributes]-dim logits
        # Applied identically to every patch, so it is equivalent to a 1×1 conv
        # on the [B, L, D] tensor.
        self.proj = nn.Sequential(
            nn.Linear(hidden_dim, bottleneck),    # 5120 → 1280
            nn.GELU(),
            nn.Linear(bottleneck, num_attributes), # 1280 → 10
        )

        self._init_weights()

    # ── Weight initialisation ────────────────────────────────────────────────

    def _init_weights(self) -> None:
        """Xavier-uniform init for linear layers, zeros for biases."""
        for module in self.proj.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    # ── Forward ──────────────────────────────────────────────────────────────

    def forward(self, F: Tensor) -> Tuple[Tensor, Tensor]:
        """
        Compute per-patch, per-attribute logits and evidence maps.

        Parameters
        ----------
        F : Tensor  ``[B, L, D]``
            FAFF-fused patch tokens from ``CrossAttention.forward()``.
            Typically ``L=576``, ``D=5120``.

        Returns
        -------
        S_a : Tensor  ``[B, num_attributes, L]``
            Raw per-patch logits (pre-sigmoid).  Pass these to
            ``mil_loss()``.
        m_a : Tensor  ``[B, num_attributes, L]``  ∈ [0, 1]
            Patch-level evidence maps (post-sigmoid).  Use these for the
            M3 token-space mask and for heatmap visualisation.

        Notes
        -----
        * The projection is shared across all ``L`` positions (parameter-
          efficient; identical to a pointwise 1×1 conv).
        * ``m_a`` is computed with ``torch.sigmoid`` which is safe under
          autocast because it operates on ``float32`` values internally.
          The returned dtype matches ``F.dtype``.
        """
        # F: [B, L, D]
        S = self.proj(F)              # [B, L, num_attributes]
        S_a = S.permute(0, 2, 1)     # [B, num_attributes, L]
        m_a = torch.sigmoid(S_a)     # [B, num_attributes, L]  ∈ [0, 1]
        return S_a, m_a

    # ── MIL Loss ─────────────────────────────────────────────────────────────

    def mil_loss(self, S_a: Tensor, y_att: Tensor) -> Tensor:
        """
        AMP-safe Multiple-Instance Learning loss.

        Pools the top-k patch logits for each attribute into a single
        image-level logit, then computes Binary Cross-Entropy with logits.

        Parameters
        ----------
        S_a : Tensor  ``[B, num_attributes, L]``
            Raw per-patch logits returned by ``forward()``.
            **Do NOT pass** ``m_a`` (sigmoid-activated) here — that would
            break numerical stability under ``bf16``/``fp16`` autocast.
        y_att : Tensor  ``[B, num_attributes]``
            Multi-label binary ground truth; values ∈ {0.0, 1.0}.
            Produced by ``EviTraceDataCollator`` as ``batch["att_labels"]``.

        Returns
        -------
        loss : Tensor  scalar
            Mean BCE loss across all attributes and batch elements.

        Algorithm
        ---------
        1. ``topk_vals = topk(S_a, k=self.topk, dim=-1).values``
              shape: ``[B, num_attributes, k]``
        2. ``img_logits = topk_vals.mean(dim=-1)``
              shape: ``[B, num_attributes]``
        3. ``loss = binary_cross_entropy_with_logits(img_logits.float(),
                                                     y_att.float())``

        Notes
        -----
        * Casting to ``.float()`` before BCE is mandatory: under ``bf16``
          autocast, intermediate activations may be ``bfloat16``, which has
          insufficient precision for the log-sum-exp in BCE.  The cast is
          cheap (scalars only).
        * ``binary_cross_entropy_with_logits`` internally computes
          ``sigmoid + BCE`` in a single numerically stable pass, avoiding
          the ``sigmoid → clamp → log`` chain that causes ``NaN`` under
          half-precision.
        * When ``y_att`` is all-zero (image not in cache), loss is still
          valid and simply pushes all patch logits toward zero — a reasonable
          weak negative signal.
        """
        # top-k pool: for each attribute, pick the k most-activated patches
        # topk operates on the last dim (L), so S_a must be [B, A, L]
        topk_vals  = torch.topk(S_a, k=min(self.topk, S_a.size(-1)),
                                 dim=-1).values      # [B, A, k]
        img_logits = topk_vals.mean(dim=-1)          # [B, A]

        # AMP-safe BCE: cast to float32 before loss computation
        loss = F.binary_cross_entropy_with_logits(
            img_logits.float(),
            y_att.float(),
        )
        return loss

    # ── Utilities ─────────────────────────────────────────────────────────────

    def heatmap(self, m_a: Tensor, attribute_idx: int,
                grid_h: int = 24, grid_w: int = 24) -> Tensor:
        """
        Reshape a single attribute's evidence map to a spatial grid.

        Parameters
        ----------
        m_a : Tensor  ``[B, num_attributes, L]``
            Evidence maps from ``forward()``.
        attribute_idx : int
            Which attribute to extract (0–9).
        grid_h, grid_w : int
            Spatial grid dimensions.  Default 24×24 for CLIP ViT-L/14 at
            336px input.

        Returns
        -------
        Tensor  ``[B, grid_h, grid_w]``
        """
        assert 0 <= attribute_idx < self.num_attributes, (
            f"attribute_idx must be in [0, {self.num_attributes - 1}], "
            f"got {attribute_idx}"
        )
        L = m_a.size(-1)
        assert L == grid_h * grid_w, (
            f"L={L} does not match grid {grid_h}×{grid_w}={grid_h*grid_w}"
        )
        return m_a[:, attribute_idx, :].reshape(-1, grid_h, grid_w)

    def num_parameters(self) -> int:
        """Return total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def extra_repr(self) -> str:
        return (
            f"hidden_dim={self.hidden_dim}, "
            f"num_attributes={self.num_attributes}, "
            f"topk={self.topk}, "
            f"params={self.num_parameters():,}"
        )
