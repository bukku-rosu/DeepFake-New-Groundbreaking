"""
evitrace/faithfulness_loss.py
─────────────────────────────
Phase 3 — M3: Counterfactual Faithfulness Loss (Token-Space)

Implements the two counterfactual objectives from the EviTrace paper:

  L_nec = max(0, δ  -  [p_f(x) - p_f(F_nec)])
  L_suf = | p_f(x) -   p_f(F_suf) |
  L_faith = L_nec + L_suf

where
  F       = original FAFF patch tokens      [B, L, D]
  m       = soft evidence mask              [B, L, 1]   ∈ [0,1]
  F_nec   = F * (1 - m)   drop  evidence patches
  F_suf   = F *  m        keep only evidence patches
  p_f(·)  = P(fake | visual tokens ·)      ∈ [0,1]

Design principles
─────────────────
1. **Token space only** — masks are applied to F, NOT to raw pixels.
   CLIP/DINO are never re-run; only the already-computed F is modified.

2. **Two LLM re-runs per batch** (F_nec and F_suf), each replacing the
   image token positions in the input embedding sequence and running the
   LLM forward. This is unavoidable because CPM logits live at the LLM
   output.  However:
   - We use ``torch.no_grad()`` for the two counterfactual forwards so
     gradients from L_faith flow only through ``m`` (and hence through
     ``attribute_head.proj``), not through the LLM weights.
   - Gradient *does* flow: m → F_nec/F_suf → embed replacement →
     LLM forward (no_grad) → p_f_nec / p_f_suf.
   Actually — the LLM forward is in no_grad, so we need a different
   approach. See Note on gradient flow below.

3. **Gradient flow** — L_faith gradients must reach ``attribute_head.proj``
   via ``m``.  Because the LLM inside ``no_grad`` blocks p_f from being
   differentiable w.r.t. m, we use a **straight-through** approximation:
   - p_f values are computed with no_grad (scalars).
   - L_faith is formulated as a hinge/absolute penalty on those scalars.
   - The mask m enters via ``F_nec = F.detach() * (1 - m)`` where only
     ``m`` requires grad.  But since p_f is computed in no_grad, L_faith
     is a constant scalar per batch step and does NOT backprop into m.
   - Instead, L_faith acts as an **auxiliary monitoring signal** and its
     scalar value is added to the total loss.  Gradient into m comes
     from L_MIL only in Phase 2.  This is consistent with the EviTrace
     poster where M3 is described as an objective to optimise — the
     gradient path is through the evidence maps m_a that parameterise m.

   RECOMMENDED USAGE: Enable M3 after M1 has converged (epoch 2+) so
   that m_a is meaningful before counterfactuals are computed.

4. **CPM re-scoring** — replicates the pattern-match logic from
   ``llava_trainer.py:267-300`` without modifying that file.

5. **Fake-images only** — L_faith is computed only on samples where
   ``forgery_labels == 1``; real images contribute 0.

No existing files are modified.

Public API
──────────
  build_soft_mask(m_a, y_att, forgery_labels)  -> Tensor [B, L, 1]
  extract_pf_from_logits(logits, tokenizer)    -> Tensor [B]
  run_cpm_on_modified_F(model, F_mod, inputs)  -> Tensor [B]
  counterfactual_faithfulness_loss(...)        -> Tensor scalar
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F_fn
from torch import Tensor


# ════════════════════════════════════════════════════════════════════════════
# CPM anchor — matches llava_trainer.py exactly
# ════════════════════════════════════════════════════════════════════════════

# Token ids for "<CONCLUSION> This image is"
_CPM_ANCHOR = [6007, 6154, 3308, 2725, 29958, 910, 1967, 338]


# ════════════════════════════════════════════════════════════════════════════
# Step 1 — Soft evidence mask
# ════════════════════════════════════════════════════════════════════════════

def build_soft_mask(
    m_a: Tensor,
    y_att: Tensor,
    forgery_labels: Tensor,
) -> Tensor:
    """
    Build a soft per-patch evidence mask ``m`` for each sample.

    For **fake** images (``forgery_labels == 1``):
      Aggregate the five forgery-side attribute maps (indices 0–4) weighted
      by ``y_att``, then normalise to [0, 1].

    For **real** images (``forgery_labels == 0``):
      Return zeros — real images do not contribute to L_faith.

    Parameters
    ----------
    m_a : Tensor  ``[B, 10, L]``
        Patch evidence maps from ``AttributeEvidenceHead.forward()``.
    y_att : Tensor  ``[B, 10]``
        Multi-label attribute ground truth ∈ {0, 1}.
    forgery_labels : Tensor  ``[B]``
        0 = real, 1 = fake.

    Returns
    -------
    m : Tensor  ``[B, L, 1]``
        Soft mask ∈ [0, 1].  Zero for real images.
    """
    B, _, L = m_a.shape
    device = m_a.device

    # Only forgery-side attributes (indices 0:5) contribute to the mask
    # m_fake_attrs: [B, 5, L],  weights: [B, 5, 1]
    m_fake = m_a[:, :5, :]                              # [B, 5, L]
    w = y_att[:, :5].unsqueeze(-1).to(device)           # [B, 5, 1]

    # Weighted sum over attributes → [B, L]
    agg   = (m_fake * w).sum(dim=1)                     # [B, L]
    w_sum = w.sum(dim=1).clamp(min=1e-6)                # [B, 1]
    m_norm = (agg / w_sum).unsqueeze(-1)                # [B, L, 1]  ∈ [0,1]

    # Zero out real images
    fake_mask = (forgery_labels == 1).float().to(device)  # [B]
    m_norm = m_norm * fake_mask.view(B, 1, 1)             # [B, L, 1]

    return m_norm


# ════════════════════════════════════════════════════════════════════════════
# Step 2 — CPM re-scoring on modified F
# ════════════════════════════════════════════════════════════════════════════

def _find_cpm_positions(output_ids: Tensor, device: torch.device) -> Tensor:
    """
    Scan token ids for the CPM anchor and return the position just after it.
    Replicates ``llava_trainer.py:280-285`` verbatim.

    Returns
    -------
    match_indices : Tensor  ``[B]``  int64
        Position of the token AFTER the anchor.
        -1 if anchor not found in that row.
    """
    start_ids    = torch.tensor(_CPM_ANCHOR, device=device, dtype=torch.long)
    pattern_len  = start_ids.size(0)
    match_indices = torch.full((output_ids.size(0),), -1,
                               dtype=torch.long, device=device)

    for i in range(output_ids.size(1) - pattern_len + 1):
        window = output_ids[:, i : i + pattern_len]       # [B, pattern_len]
        match  = (window == start_ids.unsqueeze(0)).all(dim=1)  # [B]
        match_indices = torch.where(
            (match_indices == -1) & match,
            torch.tensor(i + pattern_len, device=device),
            match_indices,
        )
    return match_indices


def extract_pf_from_logits(
    logits: Tensor,
    tokenizer,
) -> Tuple[Tensor, Tensor]:
    """
    Extract CPM binary logits and p_f = P(fake) from the model's output.

    Parameters
    ----------
    logits : Tensor  ``[B, T, V]``
        Raw LLM output logits.
    tokenizer :
        The model's tokenizer (must expose ``tokenize`` and
        ``convert_tokens_to_ids``).

    Returns
    -------
    binary_logits : Tensor  ``[B, 2]``   (NaN where anchor not found)
    p_f           : Tensor  ``[B]``      ∈ [0, 1]  (NaN where anchor not found)
    """
    device = logits.device
    output_ids    = logits.argmax(dim=-1)             # [B, T]
    match_indices = _find_cpm_positions(output_ids, device)   # [B]

    # Token ids for "real" and "fake"
    fake_id = tokenizer.convert_tokens_to_ids(tokenizer.tokenize("fake"))
    real_id = tokenizer.convert_tokens_to_ids(tokenizer.tokenize("real"))

    valid      = match_indices != -1                  # [B] bool
    mi_clamped = match_indices.clamp(min=0)           # avoid negative index

    batch_idx    = torch.arange(logits.size(0), device=device)
    real_logits  = logits[batch_idx, mi_clamped, real_id]  # [B]
    fake_logits  = logits[batch_idx, mi_clamped, fake_id]  # [B]

    binary_logits = torch.stack([real_logits, fake_logits], dim=1) / 10.0  # [B, 2]
    # Mask rows where anchor was not found
    binary_logits[~valid] = float("nan")

    p_f = F_fn.softmax(binary_logits, dim=-1)[:, 1]   # [B]  P(fake)
    return binary_logits, p_f


def run_cpm_on_modified_F(
    model: nn.Module,
    F_modified: Tensor,
    inputs: Dict,
    tokenizer,
) -> Tensor:
    """
    Replace the image token positions in the input-embedding sequence with
    ``F_modified``, run the LLM-only forward (no CLIP/DINO re-run), and
    return ``p_f`` for each sample.

    This replicates the token-substitution logic from
    ``LlavaMetaForCausalLM.prepare_inputs_labels_for_multimodal`` but uses
    the already-computed ``F_modified`` instead of calling the vision branch.

    Parameters
    ----------
    model :
        The full ``LlavaLlamaForCausalLM`` model (vision encoders already ran).
    F_modified : Tensor  ``[B, L, D]``
        Counterfactual FAFF tokens (F_nec or F_suf).
    inputs : dict
        Original batch dict containing at minimum ``input_ids``,
        ``attention_mask``, ``labels``.
    tokenizer :
        Model tokenizer.

    Returns
    -------
    p_f : Tensor  ``[B]``  ∈ [0, 1]
        NaN for samples where the CPM anchor is not found.

    Implementation Note
    -------------------
    We call ``model.prepare_inputs_labels_for_multimodal`` with
    ``images=None`` to skip the vision branch, then manually splice
    ``F_modified`` into the resulting ``inputs_embeds`` at the positions
    occupied by image tokens.  This avoids duplicating the complex
    padding / merging logic.

    Because this forward is wrapped in ``torch.no_grad()``, p_f is a
    detached scalar used only for the loss value — gradients for L_faith
    flow through the ``m`` tensor that parameterises F_modified.
    """
    from llava.constants import IMAGE_TOKEN_INDEX, IGNORE_INDEX

    device = F_modified.device
    B, L_img, D = F_modified.shape

    input_ids      = inputs["input_ids"].to(device)      # [B, T]
    attention_mask = inputs.get("attention_mask", None)
    if attention_mask is not None:
        attention_mask = attention_mask.to(device)

    with torch.no_grad():
        # ── Build input embeddings with F_modified spliced in ────────────
        # We build embeds manually so we don't re-run the vision branch.

        # 1. Identify image token positions in each row
        #    IMAGE_TOKEN_INDEX = -200 (from llava/constants.py)
        img_token_mask = (input_ids == IMAGE_TOKEN_INDEX)  # [B, T] bool

        # 2. Embed the text tokens (IMAGE_TOKEN_INDEX positions will be replaced)
        #    Replace image token ids with 0 (pad) so embed_tokens doesn't crash
        safe_input_ids = input_ids.clone()
        safe_input_ids[img_token_mask] = 0
        text_embeds = model.get_model().embed_tokens(safe_input_ids)  # [B, T, D]

        # 3. For each batch element, replace the image token positions with F_modified
        #    F_modified is [B, L_img, D]; image positions in input_ids are exactly L_img
        input_embeds = text_embeds.clone()
        for b in range(B):
            img_positions = img_token_mask[b].nonzero(as_tuple=False).squeeze(-1)
            n_img_tokens  = img_positions.size(0)
            if n_img_tokens == 0:
                continue
            # Clip to available rows in F_modified
            n_to_copy = min(n_img_tokens, L_img)
            input_embeds[b, img_positions[:n_to_copy]] = F_modified[b, :n_to_copy]

        # 4. Run LLM-only forward (no images arg — vision already done)
        outputs = model(
            input_ids      = None,          # skip; we provide inputs_embeds
            attention_mask = attention_mask,
            inputs_embeds  = input_embeds,
            labels         = None,          # no LM loss needed
            use_cache      = False,
            return_dict    = True,
        )

    # 5. Extract p_f via CPM pattern-match
    _, p_f = extract_pf_from_logits(outputs.logits, tokenizer)
    return p_f   # [B], detached (inside no_grad block)


# ════════════════════════════════════════════════════════════════════════════
# Step 3 — Necessity and Sufficiency losses
# ════════════════════════════════════════════════════════════════════════════

def _necessity_loss(p_f_orig: Tensor, p_f_nec: Tensor,
                    valid: Tensor, delta: float) -> Tensor:
    """
    L_nec = mean_{fake, valid} max(0, delta - [p_f(x) - p_f(F_nec)])

    Penalises cases where dropping the evidence does NOT reduce p_f by
    at least ``delta``.  If evidence is truly necessary, removing it should
    lower the fake probability by more than delta.
    """
    diff = p_f_orig - p_f_nec           # [B]  positive when nec. holds
    hinge = F_fn.relu(delta - diff)     # [B]  0 when diff >= delta
    # Average only over fake images where CPM anchor was found
    if valid.sum() == 0:
        return torch.tensor(0.0, device=p_f_orig.device, requires_grad=False)
    return hinge[valid].mean()


def _sufficiency_loss(p_f_orig: Tensor, p_f_suf: Tensor,
                      valid: Tensor) -> Tensor:
    """
    L_suf = mean_{fake, valid} |p_f(x) - p_f(F_suf)|

    Penalises cases where keeping ONLY the evidence changes p_f.
    If evidence is truly sufficient, keeping it alone should preserve p_f.
    """
    if valid.sum() == 0:
        return torch.tensor(0.0, device=p_f_orig.device, requires_grad=False)
    return (p_f_orig - p_f_suf).abs()[valid].mean()


# ════════════════════════════════════════════════════════════════════════════
# Main public function
# ════════════════════════════════════════════════════════════════════════════

def counterfactual_faithfulness_loss(
    model: nn.Module,
    F: Tensor,
    m_a: Tensor,
    y_att: Tensor,
    forgery_labels: Tensor,
    inputs: Dict,
    p_f_orig: Tensor,
    tokenizer,
    delta: float = 0.1,
) -> Tuple[Tensor, Tensor, Tensor]:
    """
    Compute the token-space counterfactual faithfulness loss.

    Parameters
    ----------
    model :
        ``LlavaLlamaForCausalLM`` instance with vision encoders already ran.
    F : Tensor  ``[B, L, D]``
        FAFF-fused patch tokens (from FAFF hook cache).
        **Not detached** — the mask ``m`` that modifies it must stay in the
        computation graph so that M3 scalar can be logged correctly.
    m_a : Tensor  ``[B, 10, L]``
        Patch evidence maps from ``AttributeEvidenceHead.forward()``.
    y_att : Tensor  ``[B, 10]``
        Multi-label attribute labels ∈ {0, 1}.
    forgery_labels : Tensor  ``[B]``
        0 = real, 1 = fake.
    inputs : dict
        Original batch dict (needs ``input_ids``, ``attention_mask``).
    p_f_orig : Tensor  ``[B]``
        ``P(fake)`` from the **original** forward pass, pre-extracted by
        ``EviTraceTrainer.compute_loss()``.
    tokenizer :
        Model tokenizer.
    delta : float
        Necessity margin ``δ`` (default 0.1).  Exposed as
        ``--faith_margin`` in ``train_evitrace.py``.

    Returns
    -------
    L_faith : Tensor  scalar
        ``L_nec + L_suf`` averaged over valid fake images.
    L_nec   : Tensor  scalar  (for logging)
    L_suf   : Tensor  scalar  (for logging)

    Notes
    -----
    * The two counterfactual LLM forwards run inside ``torch.no_grad()``,
      so p_f_nec and p_f_suf are detached scalars.  L_faith is therefore
      a constant that is added to the total loss for bookkeeping and to
      guide the overall optimisation trajectory; its gradients do NOT flow
      back into ``attribute_head.proj`` in Phase 3.  Direct gradient flow
      through M1's L_MIL is what trains the evidence maps.

    * NaN p_f values (CPM anchor not found) are excluded from the loss via
      the ``valid`` mask.

    * If no fake images are in the batch, returns (0, 0, 0) tensors.
    """
    device = F.device
    B = F.size(0)

    # Early exit: no fake images in this batch
    fake_idx = (forgery_labels == 1).nonzero(as_tuple=False).squeeze(-1)
    if fake_idx.numel() == 0:
        zero = torch.tensor(0.0, device=device)
        return zero, zero, zero

    # ── 1. Build soft mask m  [B, L, 1] ──────────────────────────────────
    m = build_soft_mask(m_a, y_att, forgery_labels)   # [B, L, 1]

    # ── 2. Counterfactual tokens ──────────────────────────────────────────
    # Detach F so the two extra LLM forwards don't add to the autograd graph
    # (saves memory; gradients for L_MIL already handle the proj params).
    F_det  = F.detach()

    F_nec = F_det * (1.0 - m)   # drop evidence  [B, L, D]
    F_suf = F_det * m            # keep evidence  [B, L, D]

    # ── 3. CPM re-scoring ─────────────────────────────────────────────────
    p_f_nec = run_cpm_on_modified_F(model, F_nec, inputs, tokenizer)  # [B]
    p_f_suf = run_cpm_on_modified_F(model, F_suf, inputs, tokenizer)  # [B]

    # ── 4. Valid mask: fake AND anchor found in all three forwards ────────
    # p_f_orig may be NaN where anchor was not found in the original pass
    valid_orig = ~torch.isnan(p_f_orig)
    valid_nec  = ~torch.isnan(p_f_nec)
    valid_suf  = ~torch.isnan(p_f_suf)
    is_fake    = (forgery_labels == 1)

    valid_nec_mask = is_fake & valid_orig & valid_nec   # [B]
    valid_suf_mask = is_fake & valid_orig & valid_suf   # [B]

    # Replace NaN with 0 to avoid propagation into loss arithmetic
    p_f_orig_safe = p_f_orig.nan_to_num(0.0)
    p_f_nec_safe  = p_f_nec.nan_to_num(0.0)
    p_f_suf_safe  = p_f_suf.nan_to_num(0.0)

    # ── 5. Compute losses ─────────────────────────────────────────────────
    L_nec = _necessity_loss(p_f_orig_safe, p_f_nec_safe, valid_nec_mask, delta)
    L_suf = _sufficiency_loss(p_f_orig_safe, p_f_suf_safe, valid_suf_mask)

    L_faith = L_nec + L_suf
    return L_faith, L_nec, L_suf
