"""
evitrace/train_evitrace.py
──────────────────────────
Phase 5 — EviTrace Training Entry Point

Thin launcher that:
  1. Extends the existing FakeReasoning argument classes with EviTrace-specific
     hyperparameters (λ_MIL, λ_faith, topk, δ, etc.).
  2. Loads the pretrained FakeReasoning checkpoint with strict=False.
  3. Attaches ``AttributeEvidenceHead`` directly to the model so the
     optimizer and state-dict machinery track it automatically.
  4. Optionally freezes the base model so only ``attribute_head`` trains
     (Phase 2 isolation mode).
  5. Uses ``EviTraceLazySupervisedDataset`` + ``EviTraceDataCollator`` as
     drop-in replacements for the existing dataset classes.
  6. Calls ``EviTraceTrainer`` to train.

Usage (Phase 2 isolation — trains only attribute_head, M3 disabled)
────────────────────────────────────────────────────────────────────
::

    deepspeed --include localhost:0,1 \\
        LLaVA/evitrace/train_evitrace.py \\
        --model_name_or_path  path/to/MoF_Models \\
        --model_path          path/to/FakeReasoning_weights \\
        --data_path           path/to/MMFR/forgery_reasoning_cot.json \\
        --image_folder        path/to/MMFR/images \\
        --att_cache_path      path/to/att_cache.pt \\
        --output_dir          path/to/evitrace_output \\
        --lambda_mil          1.0 \\
        --lambda_faith        0.0 \\
        --topk_mil            10 \\
        --freeze_base         True \\
        --enable_m3           False \\
        --bf16 True \\
        --per_device_train_batch_size 2 \\
        --num_train_epochs 3 \\
        --deepspeed LLaVA/scripts/zero2.json

Usage (Phase 3 — full EviTrace, M3 enabled)
────────────────────────────────────────────
::

    deepspeed --include localhost:0,1 \\
        LLaVA/evitrace/train_evitrace.py \\
        ... (same as above) ... \\
        --lambda_mil    1.0 \\
        --lambda_faith  0.1 \\
        --faith_margin  0.1 \\
        --enable_m3     True \\
        --freeze_base   False

No existing files are modified.
"""

from __future__ import annotations

import logging
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

# ── ensure LLaVA package is importable ──────────────────────────────────────
_HERE       = Path(__file__).parent
_LLAVA_ROOT = _HERE.parent
if str(_LLAVA_ROOT) not in sys.path:
    sys.path.insert(0, str(_LLAVA_ROOT))

import torch
import transformers
from transformers import HfArgumentParser

# FakeReasoning training components
from llava.train.train import (
    ModelArguments,
    DataArguments,
    TrainingArguments,
    make_supervised_data_module,
)
from llava.model.builder import load_pretrained_model
from llava.mm_utils import get_model_name_from_path
from llava.utils import disable_torch_init

# EviTrace components
from evitrace.attribute_head import AttributeEvidenceHead
from evitrace.data_parser import (
    EviTraceLazySupervisedDataset,
    EviTraceDataCollator,
    build_attribute_cache,
)
from evitrace.evitrace_trainer import EviTraceTrainer

logger = logging.getLogger(__name__)


# ════════════════════════════════════════════════════════════════════════════
# EviTrace-specific arguments
# ════════════════════════════════════════════════════════════════════════════

@dataclass
class EviTraceArguments:
    """
    Additional hyperparameters for the EviTrace training pipeline.
    All are optional with sensible defaults so the script can be run with
    minimal configuration changes from the base FakeReasoning training command.
    """

    # ── Attribute cache ────────────────────────────────────────────────────
    att_cache_path: Optional[str] = field(
        default=None,
        metadata={
            "help": (
                "Path to a .pt attribute label cache produced by "
                "evitrace.data_parser.build_attribute_cache().  "
                "If None or missing, all att_labels default to zeros(10) "
                "(MIL loss will be zero — harmless but wasteful)."
            )
        },
    )
    att_json_paths: Optional[List[str]] = field(
        default=None,
        metadata={
            "help": (
                "If att_cache_path does not exist, build it on-the-fly "
                "from these raw *_reasoning.json files.  Provide as a "
                "space-separated list."
            )
        },
    )

    # ── Loss weights ───────────────────────────────────────────────────────
    lambda_mil: float = field(
        default=1.0,
        metadata={"help": "Weight λ₁ for L_MIL (default 1.0)."},
    )
    lambda_faith: float = field(
        default=0.1,
        metadata={"help": "Weight λ₂ for L_faith = L_nec + L_suf (default 0.1)."},
    )

    # ── M1 hyperparameters ─────────────────────────────────────────────────
    topk_mil: int = field(
        default=10,
        metadata={
            "help": (
                "Number of top-k patches used for MIL pooling (default 10, "
                "≈1.7 %% of 576 patches).  Exposed as --topk_mil."
            )
        },
    )
    bottleneck_ratio: int = field(
        default=4,
        metadata={
            "help": (
                "Bottleneck ratio for AttributeEvidenceHead projection "
                "(hidden_dim // bottleneck_ratio).  Default 4 → 1280."
            )
        },
    )

    # ── M3 hyperparameters ─────────────────────────────────────────────────
    enable_m3: bool = field(
        default=False,
        metadata={
            "help": (
                "Enable M3 counterfactual faithfulness loss.  "
                "Recommended: False for epochs 0–1, True afterwards."
            )
        },
    )
    faith_margin: float = field(
        default=0.1,
        metadata={"help": "Necessity margin δ for L_nec (default 0.1)."},
    )

    # ── Freezing ───────────────────────────────────────────────────────────
    freeze_base: bool = field(
        default=True,
        metadata={
            "help": (
                "Freeze ALL base model parameters and train only "
                "model.attribute_head.  Use for Phase 2 isolation.  "
                "Set False for Phase 3 joint fine-tuning."
            )
        },
    )

    # ── Misc ───────────────────────────────────────────────────────────────
    model_path: Optional[str] = field(
        default=None,
        metadata={
            "help": (
                "Path to the pretrained FakeReasoning checkpoint directory "
                "(containing non_lora_trainables.bin, adapter_model.bin, etc.)."
            )
        },
    )


# ════════════════════════════════════════════════════════════════════════════
# Data module helper
# ════════════════════════════════════════════════════════════════════════════

def make_evitrace_data_module(
    tokenizer,
    data_args: DataArguments,
    evitrace_args: EviTraceArguments,
) -> dict:
    """
    Build train/eval datasets and collator using EviTrace drop-in subclasses.

    If ``att_cache_path`` does not exist but ``att_json_paths`` is provided,
    the cache is built on-the-fly (rank-0 only; other ranks wait via barrier).
    """
    cache_path = evitrace_args.att_cache_path

    # ── Build cache on-the-fly if needed ─────────────────────────────────
    if (cache_path is None or not os.path.isfile(cache_path)):
        if evitrace_args.att_json_paths:
            if cache_path is None:
                cache_path = str(Path(data_args.data_path).parent / "att_cache.pt")
            is_rank0 = (not torch.distributed.is_available()
                        or not torch.distributed.is_initialized()
                        or torch.distributed.get_rank() == 0)
            if is_rank0:
                logger.info(
                    "Building attribute cache from %d JSON files → %s",
                    len(evitrace_args.att_json_paths), cache_path,
                )
                build_attribute_cache(evitrace_args.att_json_paths, cache_path)
            if torch.distributed.is_available() and torch.distributed.is_initialized():
                torch.distributed.barrier()
        else:
            logger.warning(
                "att_cache_path not found and att_json_paths not provided.  "
                "All att_labels will be zeros — MIL loss will be zero."
            )

    # ── Dataset ───────────────────────────────────────────────────────────
    train_dataset = EviTraceLazySupervisedDataset(
        data_path     = data_args.data_path,
        tokenizer     = tokenizer,
        data_args     = data_args,
        att_cache_path = cache_path,
    )

    # ── Collator ──────────────────────────────────────────────────────────
    data_collator = EviTraceDataCollator(tokenizer=tokenizer)

    return {
        "train_dataset": train_dataset,
        "eval_dataset":  None,
        "data_collator": data_collator,
    }


# ════════════════════════════════════════════════════════════════════════════
# Model setup
# ════════════════════════════════════════════════════════════════════════════

def setup_model_and_tokenizer(
    model_args: ModelArguments,
    evitrace_args: EviTraceArguments,
    training_args: TrainingArguments,
):
    """
    Load pretrained FakeReasoning checkpoint and attach AttributeEvidenceHead.

    Checkpoint loading sequence
    ---------------------------
    1. ``load_pretrained_model`` loads the FakeReasoning checkpoint.
       Internally this calls ``load_state_dict(..., strict=False)`` for
       non-LoRA trainables and uses PeftModel for LoRA weights.
    2. We instantiate ``AttributeEvidenceHead`` and assign it to
       ``model.attribute_head``.  Since ``attribute_head.*`` keys are absent
       from the FakeReasoning checkpoint, they are simply absent from the
       already-loaded state dict — initialized from scratch. ✅
    3. Optionally freeze all base parameters.
    """
    disable_torch_init()

    model_path = evitrace_args.model_path or model_args.model_name_or_path
    model_name = get_model_name_from_path(model_path)

    # ── Load pretrained FakeReasoning (strict=False internally) ──────────
    logger.info("Loading FakeReasoning checkpoint from %s …", model_path)
    tokenizer, model, image_processor, context_len = load_pretrained_model(
        model_path  = model_path,
        model_base  = model_args.model_name_or_path
                       if evitrace_args.model_path else None,
        model_name  = model_name,
        device      = "cuda" if torch.cuda.is_available() else "cpu",
    )
    logger.info("Checkpoint loaded.")

    # ── Attach AttributeEvidenceHead to model ────────────────────────────
    # Must be attached BEFORE constructing EviTraceTrainer.
    hidden_dim = model.config.hidden_size   # 5120 for LLaMA-13B
    model.attribute_head = AttributeEvidenceHead(
        hidden_dim      = hidden_dim,
        num_attributes  = 10,
        topk            = evitrace_args.topk_mil,
        bottleneck_ratio = evitrace_args.bottleneck_ratio,
    )
    # Cast to match training dtype
    if training_args.bf16:
        model.attribute_head = model.attribute_head.to(torch.bfloat16)
    elif training_args.fp16:
        model.attribute_head = model.attribute_head.to(torch.float16)
    model.attribute_head = model.attribute_head.to(model.device)

    logger.info(
        "AttributeEvidenceHead attached: %d parameters",
        model.attribute_head.num_parameters(),
    )

    # ── Freeze base model (Phase 2 isolation) ────────────────────────────
    if evitrace_args.freeze_base:
        logger.info(
            "freeze_base=True: freezing all base model parameters.  "
            "Only model.attribute_head will be trained."
        )
        model.requires_grad_(False)
        for p in model.attribute_head.parameters():
            p.requires_grad = True
    else:
        logger.info(
            "freeze_base=False: all parameters trainable (joint fine-tuning)."
        )

    # ── Summary ───────────────────────────────────────────────────────────
    total_params     = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(
        "Model ready: %d total params, %d trainable (%.2f%%)",
        total_params, trainable_params, 100 * trainable_params / max(total_params, 1),
    )

    return tokenizer, model, image_processor


# ════════════════════════════════════════════════════════════════════════════
# Main
# ════════════════════════════════════════════════════════════════════════════

def train():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    parser = HfArgumentParser(
        (ModelArguments, DataArguments, TrainingArguments, EviTraceArguments)
    )
    (
        model_args,
        data_args,
        training_args,
        evitrace_args,
    ) = parser.parse_args_into_dataclasses()

    # ── 1. Load model + attach head ───────────────────────────────────────
    tokenizer, model, image_processor = setup_model_and_tokenizer(
        model_args, evitrace_args, training_args
    )

    # ── 2. Build data module ──────────────────────────────────────────────
    data_module = make_evitrace_data_module(tokenizer, data_args, evitrace_args)

    # ── 3. Build EviTrace Trainer ─────────────────────────────────────────
    trainer = EviTraceTrainer(
        model            = model,
        tokenizer        = tokenizer,
        args             = training_args,
        lambda_mil       = evitrace_args.lambda_mil,
        lambda_faith     = evitrace_args.lambda_faith,
        faith_margin     = evitrace_args.faith_margin,
        enable_m3        = evitrace_args.enable_m3,
        **data_module,
    )

    # ── 4. Train ──────────────────────────────────────────────────────────
    if list(Path(training_args.output_dir).glob("checkpoint-*")):
        logger.info("Resuming from checkpoint in %s", training_args.output_dir)
        trainer.train(resume_from_checkpoint=True)
    else:
        trainer.train()

    # ── 5. Save ───────────────────────────────────────────────────────────
    trainer.save_state()
    # save_pretrained includes model.attribute_head.* because it is attached
    # to the model and registered as an nn.Module attribute.
    model.save_pretrained(training_args.output_dir)
    tokenizer.save_pretrained(training_args.output_dir)
    logger.info("Model saved to %s", training_args.output_dir)


if __name__ == "__main__":
    train()
