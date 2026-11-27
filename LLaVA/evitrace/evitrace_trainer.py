"""
evitrace/evitrace_trainer.py
────────────────────────────
Phase 4 — EviTrace Trainer

Extends ``LLaVATrainer`` with two additional loss terms:

  L_MIL   — M1 Attribute Evidence Head (weakly supervised, Phase 2)
  L_faith — M3 Counterfactual Faithfulness (Phase 3), optional toggle

Total loss:
  L = L_LM + L_CE  +  λ₁·L_MIL  +  λ₂·(L_nec + L_suf)

Key design decisions
────────────────────
1. ``attribute_head`` is attached to ``model`` (``model.attribute_head``)
   before the trainer is constructed so PyTorch's optimizer and
   ``save_pretrained`` automatically include its parameters.

2. A ``forward_hook`` on ``model.model.crossattention`` captures the FAFF
   output tensor ``F`` without modifying any existing code.

3. Zero modifications to existing files.  ``LLaVATrainer.compute_loss``
   is called via ``super()`` unmodified; we only add terms on top.

4. All new loss scalars are logged to the trainer's metric log.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional, Tuple, Union

import torch
import torch.nn as nn
from torch import Tensor

# Existing FakeReasoning trainer
from llava.train.llava_trainer import LLaVATrainer

# EviTrace modules
from evitrace.attribute_head import AttributeEvidenceHead
from evitrace.faithfulness_loss import (
    counterfactual_faithfulness_loss,
    extract_pf_from_logits,
)

logger = logging.getLogger(__name__)


class _FAFFHook:
    """Stateful forward hook that caches the CrossAttention output tensor."""

    def __init__(self):
        self.output: Optional[Tensor] = None
        self._handle = None

    def register(self, module: nn.Module) -> None:
        self._handle = module.register_forward_hook(self._fn)

    def _fn(self, module, inp, output):
        # output = F  [B, L, D]  — gradient intact
        self.output = output

    def remove(self) -> None:
        if self._handle is not None:
            self._handle.remove()
            self._handle = None


class EviTraceTrainer(LLaVATrainer):
    """
    Extends ``LLaVATrainer`` with M1 (MIL) and M3 (faithfulness) losses.

    Parameters
    ----------
    lambda_mil : float
        Weight for ``L_MIL`` (default 1.0).  Set to 0 to disable M1.
    lambda_faith : float
        Weight for ``L_faith = L_nec + L_suf`` (default 0.1).
        Ignored when ``enable_m3=False``.
    faith_margin : float
        Necessity margin ``δ`` (default 0.1).
    enable_m3 : bool
        Toggle M3 faithfulness loss.  Recommend False for epoch 0–1 until
        ``m_a`` maps are meaningful, then switch on.
    tokenizer :
        The model's tokenizer.  Required when ``enable_m3=True`` for CPM
        re-scoring.

    Notes
    -----
    ``model.attribute_head`` must already be set before constructing this
    trainer (done in ``train_evitrace.py``):

    ::

        model.attribute_head = AttributeEvidenceHead(hidden_dim=5120, ...)
        trainer = EviTraceTrainer(model=model, ...)
    """

    def __init__(
        self,
        *args,
        lambda_mil: float   = 1.0,
        lambda_faith: float = 0.1,
        faith_margin: float = 0.1,
        enable_m3: bool     = False,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)

        self.lambda_mil   = lambda_mil
        self.lambda_faith = lambda_faith
        self.faith_margin = faith_margin
        self.enable_m3    = enable_m3

        # FAFF hook — registered after super().__init__ so self.model is set
        self._faff_hook = _FAFFHook()
        self._faff_hook.register(self.model.model.crossattention)
        logger.info("EviTraceTrainer: registered FAFF hook on "
                    "model.model.crossattention")

        # Validate that attribute_head is attached to model
        if not hasattr(self.model, "attribute_head"):
            raise AttributeError(
                "model.attribute_head not found.  Attach the AttributeEvidenceHead "
                "to the model before constructing EviTraceTrainer:\n"
                "    model.attribute_head = AttributeEvidenceHead(...)"
            )
        logger.info(
            "EviTraceTrainer: attribute_head detected with %d parameters",
            self.model.attribute_head.num_parameters(),
        )

    # ── Loss computation ──────────────────────────────────────────────────

    def compute_loss(
        self,
        model: nn.Module,
        inputs: Dict[str, Any],
        return_outputs: bool = False,
    ) -> Union[Tensor, Tuple[Tensor, Any]]:
        """
        Compute total EviTrace loss.

        Steps
        -----
        1. Run the standard FakeReasoning forward (L_LM + L_CE) via
           ``super().compute_loss()``.  The FAFF hook fires here and
           stores ``F`` in ``self._faff_hook.output``.
        2. Pass ``F`` through ``model.attribute_head`` → ``S_a``, ``m_a``.
        3. Compute ``L_MIL = attribute_head.mil_loss(S_a, att_labels)``.
        4. Optionally compute ``L_faith`` (M3).
        5. Return combined loss.
        """
        # ── 1. Standard FakeReasoning forward ────────────────────────────
        base_result = super().compute_loss(model, inputs, return_outputs=True)
        loss_base, outputs = base_result

        # ── 2. Retrieve FAFF output ───────────────────────────────────────
        F = self._faff_hook.output   # [B, L, D]
        if F is None:
            logger.warning(
                "FAFF hook returned None — CrossAttention may not have been "
                "called (e.g., text-only batch).  Skipping M1/M3 losses."
            )
            return (loss_base, outputs) if return_outputs else loss_base

        # ── 3. M1: Attribute Evidence Head ───────────────────────────────
        att_labels = inputs.get("att_labels", None)
        L_MIL = torch.tensor(0.0, device=F.device)

        if att_labels is not None and self.lambda_mil > 0:
            S_a, m_a = model.attribute_head(F)        # [B,10,L] each
            L_MIL = model.attribute_head.mil_loss(S_a, att_labels)
        else:
            # No attribute labels in this batch (e.g., text-only) — produce
            # m_a for M3 anyway if needed
            S_a, m_a = model.attribute_head(F)

        # ── 4. M3: Counterfactual Faithfulness (optional) ─────────────────
        L_faith = torch.tensor(0.0, device=F.device)
        L_nec   = torch.tensor(0.0, device=F.device)
        L_suf   = torch.tensor(0.0, device=F.device)

        if self.enable_m3 and self.lambda_faith > 0:
            forgery_labels = inputs.get("forgery_labels", None)
            if forgery_labels is not None:
                # Extract p_f from the original forward pass
                p_f_orig = self._extract_pf_safe(outputs)
                if p_f_orig is not None:
                    L_faith, L_nec, L_suf = counterfactual_faithfulness_loss(
                        model          = model,
                        F              = F,
                        m_a            = m_a,
                        y_att          = att_labels if att_labels is not None
                                         else torch.zeros_like(m_a[:, :, 0].permute(1, 0)[:, :10]),
                        forgery_labels = forgery_labels,
                        inputs         = inputs,
                        p_f_orig       = p_f_orig,
                        tokenizer      = self.tokenizer,
                        delta          = self.faith_margin,
                    )

        # ── 5. Combined loss ──────────────────────────────────────────────
        loss = (
            loss_base
            + self.lambda_mil   * L_MIL
            + self.lambda_faith * L_faith
        )

        # ── 6. Logging ────────────────────────────────────────────────────
        self._log_extra(loss_base, L_MIL, L_nec, L_suf, L_faith)

        return (loss, outputs) if return_outputs else loss

    # ── Helpers ────────────────────────────────────────────────────────────

    def _extract_pf_safe(self, outputs) -> Optional[Tensor]:
        """
        Extract p_f from the current batch's LLM outputs using CPM logic.
        Returns None on any failure (e.g., outputs has no logits).
        """
        try:
            logits = outputs.logits         # [B, T, V]
            _, p_f = extract_pf_from_logits(logits, self.tokenizer)
            return p_f
        except Exception as e:
            logger.debug("EviTraceTrainer: p_f extraction failed: %s", e)
            return None

    def _log_extra(
        self,
        loss_base: Tensor,
        L_MIL: Tensor,
        L_nec: Tensor,
        L_suf: Tensor,
        L_faith: Tensor,
    ) -> None:
        """Log extra scalars to the trainer's internal metrics."""
        try:
            self.log({
                "train/loss_base":  loss_base.detach().item(),
                "train/L_MIL":      L_MIL.detach().item(),
                "train/L_nec":      L_nec.detach().item(),
                "train/L_suf":      L_suf.detach().item(),
                "train/L_faith":    L_faith.detach().item(),
            })
        except Exception:
            # log() may not be available outside training loop
            pass

    # ── Cleanup ────────────────────────────────────────────────────────────

    def __del__(self):
        """Remove hook to avoid memory leaks if trainer is garbage collected."""
        try:
            self._faff_hook.remove()
        except Exception:
            pass
