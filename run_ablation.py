"""Train and evaluate one cross-dataset FlawTrace ablation."""
import argparse
import fcntl
import json
from pathlib import Path
import shlex
import subprocess
import sys

import config

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--direction", required=True, choices=("mvtec_to_visa", "visa_to_mvtec"))
    parser.add_argument("--shots", type=int, choices=(0, 1, 2, 4), default=1,
                        help="healthy references shown together at test time (default: 1)")
    parser.add_argument("--embedding", choices=("clip", "dino"),
                        help="use this encoder for all segmentation features (default: original SAM image + CLIP reference inputs)")
    parser.add_argument("--mask-head", choices=("sam", "dino", "clip", "clip-patches"), default="sam")
    parser.add_argument("--seg", action=argparse.BooleanOptionalAction, default=None,
                        help="condition the learned mask head on Qwen’s <SEG> state (default: on)")
    parser.add_argument("--multiscale", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--reuse-baseline", action="store_true",
                        help="use the final VLM checkpoint from this direction's original transfer run")
    parser.add_argument("--reuse-sam-heads", action="store_true",
                        help="also evaluate the three completed baseline SAM heads (single-scale SAM only)")
    parser.add_argument("--dry-run", action="store_true", help="print stages and paths without reading or writing runs")
    args = parser.parse_args()
    if args.mask_head == "clip-patches" and args.seg:
        parser.error("--seg requires a learned mask head (sam, dino or clip)")
    use_seg = args.seg if args.seg is not None else args.mask_head != "clip-patches"
    if args.reuse_sam_heads and args.embedding:
        parser.error("Baseline SAM heads require their original SAM image embeddings. Omit --embedding or --reuse-sam-heads.")
    if args.reuse_sam_heads and (not args.reuse_baseline or args.mask_head != "sam" or args.multiscale or not use_seg):
        parser.error("--reuse-sam-heads requires --reuse-baseline, --mask-head sam and --no-multiscale with SEG enabled")
    train, test = args.direction.split("_to_")
    source = config.RUNS / args.direction
    scale = "multi" if args.multiscale else "single"
    mode = "baseline" if args.reuse_baseline else "fresh"
    if args.reuse_sam_heads:
        mode += "_heads"
    head = {"sam": "sam", "dino": "dino", "clip": "clip_query", "clip-patches": "clip_patches"}[args.mask_head]
    if not use_seg and args.mask_head != "clip-patches":
        head += "_no_seg"
    if args.embedding:
        head = f"{args.embedding}_emb_{head}"
    name = f"ablations/{args.direction}/{head}_{scale}_{args.shots}shot_{mode}"
    print("Output:", config.RUNS / name, flush=True)

    def stage(script, *options):
        cmd = [sys.executable, str(ROOT / script), *map(str, options)]
        print(shlex.join(cmd), flush=True)
        if not args.dry_run:
            subprocess.run(cmd, cwd=ROOT, check=True)

    options = ["--name", name]
    training = ["--train", train, "--shots", args.shots, "--mask-head", args.mask_head]
    if args.embedding:
        training.extend(["--embedding", args.embedding])
    if not use_seg and args.mask_head != "clip-patches":
        training.append("--no-seg")
    if args.multiscale:
        training.append("--multiscale")
    if args.reuse_baseline:
        checkpoint = source / f"checkpoint_{config.VLM['steps']}"
        if not args.dry_run:
            if not (checkpoint / "state.pt").is_file():
                parser.error(f"Final baseline checkpoint is not ready: {checkpoint}")
            settings = json.loads((source / "config.json").read_text())
            expected = dict(config.VLM, train=train, test=test, use_reference=True, use_type=True)
            if settings != expected:
                parser.error(f"{source} does not have the default transfer training settings")
        training += ["--checkpoint", checkpoint]
    if args.reuse_sam_heads and not args.dry_run:
        import torch
        for seed in range(3):
            path = source / f"mask_head_seg_map_residual_seed{seed}.pt"
            if not path.is_file() or torch.load(path, map_location="cpu", weights_only=False)["step"] != config.MASK["steps"]:
                parser.error(f"Final baseline SAM head is not ready: {path}")
    sizes = ([518] if args.embedding else []) + ([252, 140] if args.multiscale else [])
    embedding = args.embedding or "clip"
    cache_script = f"cache_{embedding}_features.py"
    for dataset in (train, test):
        for size in sizes:
            cache_args = (cache_script, "--dataset", dataset, "--size", size)
            if args.dry_run:
                stage(*cache_args)
                continue
            folder = config.feature_cache(dataset, embedding, size)
            folder.mkdir(parents=True, exist_ok=True)
            with (folder / ".build.lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                stage(*cache_args)
    stage("train_vlm.py", *options, *training)
    stage("run_vlm.py", *options)
    if args.reuse_sam_heads:
        stage("evaluate.py", *options, "--heads", source, "--baseline-heads-only")
    else:
        if args.mask_head != "clip-patches":
            stage("train_mask.py", *options)
        stage("evaluate.py", *options)
    stage("evaluate_text.py", *options)


if __name__ == "__main__":
    main()
