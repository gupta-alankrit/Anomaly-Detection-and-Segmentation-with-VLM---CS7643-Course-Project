"""Stage 3: train the mask head on the training dataset.

    python train_mask.py --name visa_to_mvtec                # the full pipeline: <SEG> + map + backbone features
    python train_mask.py --name visa_to_mvtec --no-residual  # without backbone features

Ablations (any combination):
    --no-seg        no <SEG> state (one learned prompt for all images instead)
    --no-map        no anomaly map
    --no-residual   no CLIP difference features

Each update uses 16 pairs: 12 defective (random categories) and 4 healthy.
Loss: 2 x pixel BCE (defect pixels x 5) + 0.5 x Dice.

Writes results/final/<name>/mask_head_<version>_seed<k>.pt, with the full training state.
Run the same command again to continue an interrupted training.
"""
import argparse
import json
import time

import numpy as np
import torch
from transformers import SamModel

import config
from arch.sam_head import MaskHead, mask_loss
from data.mask_inputs import MaskInputs
from reproducibility import restore_rng, rng_state, seed_run


def version_name(use_seg, use_map, use_residual):
    parts = [name for name, used in (("seg", use_seg), ("map", use_map), ("residual", use_residual)) if used]
    return "+".join(parts) or "image only"


def build_head(sam, version, cfg):
    if version in ("clip_query", "clip_query+seg"):
        from arch.query_patch_head import QueryPatchHead
        return QueryPatchHead(cfg["seg_width"], version.endswith("+seg"))
    if version == "clip":
        from arch.clip_pipeline import ClipDecoder
        return ClipDecoder(cfg["seg_width"], 3 if cfg["multiscale"] else 1)
    return MaskHead(sam, "seg" in version, "map" in version, "residual" in version, layers=len(cfg["clip_layers"]),
                    feature_width=cfg["feature_width"], feature_dropout=cfg["feature_dropout"],
                    seg_width=cfg.get("seg_width", 2048), dino_decoder=version.startswith("dino+"),
                    patch_image=bool(cfg.get("embedding")))


def head_file(run, version, seed):
    return run / f"mask_head_{version.replace('+', '_').replace(' ', '_')}_seed{seed}.pt"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--no-seg", action="store_true")
    parser.add_argument("--no-map", action="store_true")
    parser.add_argument("--no-residual", action="store_true")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--steps", type=int, default=config.MASK["steps"])
    args = parser.parse_args()

    cfg = dict(config.MASK, steps=args.steps)
    run = config.RUNS / args.name
    settings = json.loads((run / "config.json").read_text())
    cfg["embedding"] = settings.get("embedding")
    use_seg = settings.get("mask_use_seg", True) and not args.no_seg
    version = version_name(use_seg, not args.no_map, not args.no_residual)
    cfg["multiscale"] = settings.get("multiscale", False)
    if settings.get("mask_head") == "clip_patches":
        print("CLIP patches have no mask parameters to train. Next: evaluate.py --name", args.name)
        return
    if settings.get("mask_head") == "dino":
        version = f"dino+{version}"
    if settings.get("mask_head") == "clip":
        version = "clip"
    if settings.get("mask_head") == "clip_query":
        if args.no_map or args.no_residual:
            parser.error("--no-map and --no-residual are SAM ablations")
        version = "clip_query+seg" if use_seg else "clip_query"
    sam = None if settings.get("mask_head") in ("clip", "clip_query") else SamModel.from_pretrained(cfg["sam_id"]).to("cuda").eval().requires_grad_(False)
    data = MaskInputs(run, sam, cfg["clip_layers"])
    cfg["seg_width"] = data.seg.shape[1]
    if sam is not None:
        sam.vision_encoder = None   # only the decoder is needed from here on
    torch.cuda.empty_cache()

    label, category = data.pair["label"][data.train_pairs], data.pair["category"][data.train_pairs]
    healthy = data.train_pairs[~label]
    defective = {c: data.train_pairs[label & (category == c)] for c in sorted(set(category))}
    categories = list(defective)
    print(f"version: {version} · train on {data.train}: {int(label.sum())} defective and {len(healthy)} healthy pairs")

    for seed in args.seeds:
        file = head_file(run, version, seed)
        state = torch.load(file, map_location="cuda", weights_only=False) if file.exists() else None
        if state and state["step"] >= args.steps:
            print(f"seed {seed}: already trained")
            continue
        rng = seed_run(seed)
        head = build_head(sam, version, cfg).to("cuda")
        new = head.new_parameters()
        decoder_params = [p for p in head.parameters() if all(p is not q for q in new)]
        optimizer = torch.optim.AdamW([dict(params=decoder_params, lr=cfg["lr_decoder"]), dict(params=new, lr=cfg["lr_new"])],
                                      weight_decay=cfg["weight_decay"])
        schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: min(1, (s + 1) / cfg["warmup_steps"]))
        log, first = [], 1
        if state:   # continue exactly where this head stopped
            head.load_state_dict(state["head"])
            optimizer.load_state_dict(state["optimizer"])
            schedule.load_state_dict(state["schedule"])
            restore_rng(rng, state)
            log, first = state["log"], state["step"] + 1
            print(f"seed {seed}: resumed from step {state['step']}")

        def save(step):
            torch.save(dict(arm=version, seed=seed, step=step, head=head.state_dict(), optimizer=optimizer.state_dict(),
                            schedule=schedule.state_dict(), log=log, settings=cfg, **rng_state(rng)), file)

        started = time.time()
        for step in range(first, args.steps + 1):
            head.train()
            n_defective = cfg["batch"] - cfg["healthy_in_batch"]
            index = np.concatenate([[rng.choice(defective[c]) for c in rng.choice(categories, n_defective)],
                                    rng.choice(healthy, cfg["healthy_in_batch"], replace=False)])
            inputs, truth = data.batch(index, getattr(head, "features", None) is not None)
            loss, bce, dice = mask_loss(head(*inputs), truth, cfg["bce_weight"], cfg["dice_weight"],
                                        cfg["defect_pixel_weight"])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), cfg["clip_norm"])
            optimizer.step()
            schedule.step()
            log.append(dict(arm=version, seed=seed, step=step, loss=float(loss), bce=bce, dice=dice))
            if step % 250 == 0 or step == args.steps:
                print(f"{version} · seed {seed} · step {step} · loss {np.mean([r['loss'] for r in log[-100:]]):.3f} · "
                      f"{(time.time() - started) / 60:.1f} min", flush=True)
                save(step)
        del head, optimizer
        torch.cuda.empty_cache()
    print("Done. Next: evaluate.py --name", args.name)


if __name__ == "__main__":
    main()
