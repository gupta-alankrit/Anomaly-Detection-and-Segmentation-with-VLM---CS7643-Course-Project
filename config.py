"""Paths and settings of the final pipeline. Every script reads its defaults from here."""
import os
from pathlib import Path

# Datasets, caches and results live under this folder (default: the folder that contains this repository).
PROJECT = Path(os.environ.get("FLAWTRACE_ROOT", Path(__file__).resolve().parents[1]))
DATA_ROOTS = {
    "visa": PROJECT / "baselines/adaptclip/datasets/visa",
    "mvtec": PROJECT / "baselines/adaptclip/datasets/mvtec",
}
CLIP_CACHE = {k: PROJECT / "data/feature_cache" / f"{k}_clip_vit_l14_518" for k in DATA_ROOTS}
SAM_CACHE = {k: PROJECT / "data/feature_cache" / f"{k}_sam_vit_b_1024" for k in DATA_ROOTS}
HF_CACHE = PROJECT / "data/hf_cache"
RUNS = PROJECT / "results/final"

DINO_MODEL = "facebook/dinov2-large"


def feature_cache(dataset, embedding="clip", size=518):
    base = CLIP_CACHE[dataset]
    if embedding == "clip":
        return base if size == 518 else base.with_name(f"{dataset}_clip_vit_l14_{size}")
    if embedding == "dino":
        return base.with_name(f"{dataset}_dinov2_large_{size}")
    raise ValueError(f"Unknown embedding: {embedding}")


# The name written into the prompt for every category.
NAMES = {
    "candle": "candle", "capsules": "capsules", "cashew": "cashew", "chewinggum": "chewing gum",
    "fryum": "fryum", "macaroni1": "macaroni", "macaroni2": "macaroni", "pcb1": "printed circuit board",
    "pcb2": "printed circuit board", "pcb3": "printed circuit board", "pcb4": "printed circuit board",
    "pipe_fryum": "pipe fryum",
    "bottle": "bottle", "cable": "cable", "capsule": "capsule", "carpet": "carpet", "grid": "grid",
    "hazelnut": "hazelnut", "leather": "leather", "metal_nut": "metal nut", "pill": "pill", "screw": "screw",
    "tile": "tile", "toothbrush": "toothbrush", "transistor": "transistor", "wood": "wood", "zipper": "zipper",
}

VLM = dict(
    model_id="Qwen/Qwen3-VL-2B-Instruct",
    image_long_side=1024,
    seed=42,
    # LoRA on the language model's attention projections
    lora_rank=16, lora_alpha=32, lora_dropout=0.05, lora_targets=["q_proj", "k_proj", "v_proj", "o_proj"],
    # training
    steps=1200, save_every=300, lr=1e-4, weight_decay=0.01, warmup_steps=30, clip_norm=1.0,
    pairs_per_step=8, train_chunk=2, first_token_weight=5.0,
    unnamed_share=0.2, unnamed="given object",
    # scoring
    eval_batch=8, forced_new_tokens=24, max_new_tokens=48,
    seg_token="<|fim_middle|>",   # an unused token of the tokenizer, used as <SEG>
    yes_tokens=["Yes", " Yes"], no_tokens=["No", " No"],
    # pair lists
    test_references=3, mask_refs_per_defect=2, mask_healthy_per_category=100,
)

# Prompt and answers. The two ablation switches of the VLM change only these.
PROMPT_WITH_REFERENCE = ("The first image shows a normal sample of {name} with no defects. "
                         "Does the second image show {name} with any defect or anomaly? Answer Yes or No, then describe it.")
PROMPT_NO_REFERENCE = "Does this image show {name} with any defect or anomaly? Answer Yes or No, then describe it."
ANSWER_HEALTHY = "No. This {name} has no defect."
ANSWER_DEFECT_WITH_TYPE = "Yes. This {name} has a defect: {types}. {seg}"
ANSWER_DEFECT_NO_TYPE = "Yes. This {name} has a defect. {seg}"
FORCED_START_WITH_TYPE = "Yes. This {name} has a defect:"
FORCED_START_NO_TYPE = "Yes. This {name} has a defect."

MASK = dict(
    sam_id="facebook/sam-vit-base",
    clip_layers=[6, 12, 18, 24],
    steps=500, batch=16, healthy_in_batch=4,
    lr_decoder=1e-4, lr_new=1e-3, weight_decay=0.01, warmup_steps=50, clip_norm=1.0,
    bce_weight=2.0, dice_weight=0.5, defect_pixel_weight=5.0,
    feature_width=64, feature_dropout=0.1, sam_batch=8,
)

# AdaptCLIP with one reference on the same protocol: image AUROC, pixel AP, pixel AUROC (%).
ADAPTCLIP = {("visa", "mvtec"): (94.5, 53.7, 94.3), ("mvtec", "visa"): (90.5, 39.0, 96.9)}
