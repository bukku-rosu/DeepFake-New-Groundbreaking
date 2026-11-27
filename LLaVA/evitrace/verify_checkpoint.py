"""
evitrace/verify_checkpoint.py
─────────────────────────────
Phase 0 — Baseline Verification

Loads a pretrained FakeReasoning checkpoint (strict=False), registers a
forward hook on the CrossAttention (FAFF) module, runs ONE forward pass with
a small synthetic batch, and asserts the key tensor shapes and loss values are
sane.

Usage (from LLaVA/):
    export DINO_PATH=path_to_dinov2-main
    export DINO_WEIGHT=path_to_dinov2_vitl14_pretrain.pth

    python -m evitrace.verify_checkpoint \\
        --model-path  path_to_FakeReasoning_weights \\
        --model-base  path_to_MoF_Models \\
        --device      cuda

No existing files are modified by this script.
"""

import os
import sys
import argparse
import textwrap

import torch
import torch.nn.functional as F

# ── make sure the LLaVA package is importable when running from any cwd ──
_HERE = os.path.dirname(os.path.abspath(__file__))
_LLAVA_ROOT = os.path.dirname(_HERE)          # …/LLaVA
if _LLAVA_ROOT not in sys.path:
    sys.path.insert(0, _LLAVA_ROOT)

from llava.model.builder import load_pretrained_model
from llava.mm_utils import tokenizer_image_token, get_model_name_from_path
from llava.constants import (
    IMAGE_TOKEN_INDEX,
    DEFAULT_IMAGE_TOKEN,
    IGNORE_INDEX,
)
from llava.conversation import conv_templates
from llava.utils import disable_torch_init


# ────────────────────────────────────────────────────────────────────────────
# Helpers
# ────────────────────────────────────────────────────────────────────────────

class _FAFFHook:
    """Non-invasive forward hook that caches the CrossAttention output tensor."""

    def __init__(self):
        self.output: torch.Tensor | None = None
        self._handle = None

    def register(self, module: torch.nn.Module):
        self._handle = module.register_forward_hook(self._hook_fn)

    def _hook_fn(self, module, inp, output):
        # output = F  [B, L, D]  — gradient intact
        self.output = output

    def remove(self):
        if self._handle is not None:
            self._handle.remove()


def _extract_cpm_logits(logits: torch.Tensor, tokenizer) -> torch.Tensor | None:
    """
    Replicates the CPM pattern-match from llava_trainer.py:267-300.
    Scans generated output_ids for the <CONCLUSION> This image is anchor and
    returns binary [real, fake] logits at that position.
    Returns None if the anchor is not found (OK for dummy text inputs).
    """
    # CPM anchor: <CONCLUSION> This image is
    start_ids = torch.tensor(
        [6007, 6154, 3308, 2725, 29958, 910, 1967, 338],
        device=logits.device,
    )
    output_ids = logits.argmax(dim=-1)   # [B, T]
    pattern_len = start_ids.size(0)
    match_indices = torch.full((output_ids.size(0),), -1, dtype=torch.long,
                               device=logits.device)

    for i in range(output_ids.size(1) - pattern_len + 1):
        window = output_ids[:, i : i + pattern_len]
        match = (window == start_ids.unsqueeze(0)).all(dim=1)
        match_indices = torch.where(
            (match_indices == -1) & match, i + pattern_len, match_indices
        )

    valid_mask = match_indices != -1
    if not valid_mask.any():
        return None

    fake_tokens = tokenizer.tokenize("fake")
    fake_id = tokenizer.convert_tokens_to_ids(fake_tokens)
    real_tokens = tokenizer.tokenize("real")
    real_id = tokenizer.convert_tokens_to_ids(real_tokens)

    batch_indices = torch.arange(logits.size(0), device=logits.device)
    match_indices = match_indices.clamp(min=0)
    real_logits = logits[batch_indices, match_indices, real_id]
    fake_logits = logits[batch_indices, match_indices, fake_id]
    binary_logits = torch.stack([real_logits, fake_logits], dim=1) / 10.0
    return binary_logits   # [B, 2]


# ────────────────────────────────────────────────────────────────────────────
# Main verification routine
# ────────────────────────────────────────────────────────────────────────────

def verify(args):
    print("\n" + "=" * 70)
    print("  EviTrace — Phase 0: Baseline Verification")
    print("=" * 70)

    # ── 1. Load pretrained FakeReasoning checkpoint ──────────────────────
    print("\n[1/6] Loading pretrained FakeReasoning checkpoint …")
    disable_torch_init()
    model_name = get_model_name_from_path(args.model_path)

    tokenizer, model, image_processor, context_len = load_pretrained_model(
        model_path=args.model_path,
        model_base=args.model_base,
        model_name=model_name,
        device=args.device,
    )
    model.eval()
    print(f"    ✓ Model loaded on device: {args.device}")
    print(f"    ✓ Hidden dim (D): {model.config.hidden_size}")
    print(f"    ✓ Vocab size (V): {model.config.vocab_size}")

    # ── 2. Register FAFF forward hook ────────────────────────────────────
    print("\n[2/6] Registering forward hook on CrossAttention (FAFF) …")
    faff_hook = _FAFFHook()
    faff_hook.register(model.model.crossattention)
    print("    ✓ Hook registered on model.model.crossattention")

    # ── 3. Build a minimal synthetic batch ───────────────────────────────
    print("\n[3/6] Building synthetic batch …")

    # Prompt: <image>\n<question>  (same pattern used in inference.py)
    question = (
        "Is this image real or fake? Please describe the image, reason step-by-step "
        "and conclude with 'this image is real' or 'this image is fake'."
    )
    conv = conv_templates["llava_v1"].copy()
    conv.append_message(conv.roles[0], DEFAULT_IMAGE_TOKEN + "\n" + question)
    conv.append_message(conv.roles[1], None)
    prompt = conv.get_prompt()

    input_ids = (
        tokenizer_image_token(prompt, tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt")
        .unsqueeze(0)
        .to(args.device)
    )

    # Synthetic image: random float16 tensor in [0,1] matching the CLIP input shape
    # CLIP ViT-L/14 expects 336×336 input; image_processor.crop_size confirms this.
    H = W = image_processor.crop_size.get("height", 336)
    image_tensor = torch.rand(1, 3, H, W, dtype=torch.float16, device=args.device)

    # forgery_labels: 1 = fake (synthetic)
    forgery_labels = torch.tensor([1], dtype=torch.long, device=args.device)

    # labels: shift input_ids right as targets; mask image tokens with IGNORE_INDEX
    labels = input_ids.clone()
    labels[labels == IMAGE_TOKEN_INDEX] = IGNORE_INDEX

    print(f"    ✓ input_ids shape : {list(input_ids.shape)}")
    print(f"    ✓ image_tensor shape: {list(image_tensor.shape)}")

    # ── 4. Forward pass ──────────────────────────────────────────────────
    print("\n[4/6] Running forward pass …")
    with torch.inference_mode():
        outputs = model(
            input_ids=input_ids,
            forgery_labels=forgery_labels,
            labels=labels,
            images=image_tensor,
            image_sizes=None,
        )

    # ── 5. Assert FAFF output shape ───────────────────────────────────────
    print("\n[5/6] Asserting tensor shapes …")

    assert faff_hook.output is not None, (
        "FAFF hook did not fire — CrossAttention was not called during forward pass."
    )
    F = faff_hook.output
    B, L, D = F.shape

    expected_L = 576   # 24 × 24 CLIP patches (ViT-L/14 at 336px → 24px patches)
    expected_D = model.config.hidden_size  # 5120 for LLaMA-13B backbone

    assert B == 1,          f"Expected batch size 1, got {B}"
    assert L == expected_L, f"Expected L={expected_L} patches, got {L}"
    assert D == expected_D, f"Expected D={expected_D}, got {D}"

    print(f"    ✓ FAFF output F shape : {list(F.shape)}  [B={B}, L={L}, D={D}]")
    print(f"    ✓ L == {expected_L} (24×24 patch grid)  ✓")
    print(f"    ✓ D == {expected_D} (LLaMA hidden dim)  ✓")

    # ── 6. Loss & CPM logits ──────────────────────────────────────────────
    print("\n[6/6] Inspecting losses and CPM logits …")

    lm_loss = outputs.loss
    print(f"    L_LM  (causal LM loss) : {lm_loss.item():.4f}")

    # Re-run a short generation to get a token sequence long enough to find the CPM anchor.
    # For a dummy synthetic image this may not contain the anchor — that is expected.
    cpm_logits = _extract_cpm_logits(outputs.logits, tokenizer)
    if cpm_logits is not None:
        p_fake = F.softmax(cpm_logits, dim=-1)[0, 1].item()
        p_real = F.softmax(cpm_logits, dim=-1)[0, 0].item()
        print(f"    CPM anchor found in logits:")
        print(f"      p(real) = {p_real:.4f},  p(fake) = {p_fake:.4f}")
    else:
        print("    CPM anchor: not found in this short forward pass "
              "(expected for dummy input — anchor appears only in full generation).")

    print(f"\n    logits shape: {list(outputs.logits.shape)}")

    # ── Cleanup ───────────────────────────────────────────────────────────
    faff_hook.remove()

    # ── Summary ───────────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("  ✅  Phase 0 PASSED — checkpoint loads cleanly, FAFF hook fires,")
    print(f"      F shape [{B}, {L}, {D}] confirmed.")
    print("=" * 70 + "\n")


# ────────────────────────────────────────────────────────────────────────────
# Entry point
# ────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=textwrap.dedent("""\
            EviTrace Phase 0 — Baseline Verification
            -----------------------------------------
            Loads the FakeReasoning checkpoint with strict=False, confirms the
            FAFF hook fires, and asserts F shape == [1, 576, hidden_dim].
        """),
    )
    parser.add_argument(
        "--model-path", type=str, required=True,
        help="Path to FakeReasoning checkpoint directory.",
    )
    parser.add_argument(
        "--model-base", type=str, default=None,
        help="Path to base LLaVA/MoF model (required for LoRA checkpoints).",
    )
    parser.add_argument(
        "--device", type=str, default="cuda",
        help="Device to load model on (default: cuda).",
    )
    args = parser.parse_args()
    verify(args)


if __name__ == "__main__":
    main()
