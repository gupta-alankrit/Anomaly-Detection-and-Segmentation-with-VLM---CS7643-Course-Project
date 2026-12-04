"""Stage 1: train the VLM's LoRA on every category of one dataset.

    python train_vlm.py --train visa  --name visa_to_mvtec
    python train_vlm.py --train mvtec --name mvtec_to_visa

Ablations:
    --no-reference   the model sees only the query image
    --no-type        the answer does not name the defect type
    --steps 0        no training at all (the original model, zero-shot)

Within one dataset (train and test on different categories of VisA):
    python train_vlm.py --train visa --test visa --name visa_split \
        --train-categories candle chewinggum fryum macaroni1 macaroni2 pcb2 pcb4 pipe_fryum \
        --test-categories cashew pcb1 --test-references 5
    --checkpoint <folder>   use this already trained LoRA instead of training

Each update uses 8 pairs from 8 different categories, half healthy and half defective, with a
reference drawn at random from the category's healthy training images. Loss: next-token
cross-entropy on the answer, first token (Yes/No) weighted x 5.

Writes results/final/<name>/: config.json, pairs.npz, checkpoint_<step>/, train_log.csv.
Every checkpoint holds the full training state; run the same command again to continue.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

import config
from arch.vlm import AnomalyVLM
from data.datasets import build_pairs, category_pools, defect_types, inference_references, load_records, save_pairs, write_csv
from reproducibility import restore_rng, rng_state, seed_run


def last_checkpoint(run):
    steps = [int(p.name.split("_")[1]) for p in run.glob("checkpoint_*") if (p / "state.pt").exists()]
    return max(steps, default=0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", choices=["visa", "mvtec"], required=True)
    parser.add_argument("--name", required=True, help="run folder under results/final/")
    parser.add_argument("--steps", type=int, default=config.VLM["steps"])
    parser.add_argument("--no-reference", action="store_true")
    parser.add_argument("--no-type", action="store_true")
    parser.add_argument("--test", choices=["visa", "mvtec"], default=None, help="default: the other dataset")
    parser.add_argument("--train-categories", nargs="+", default=None, help="default: all")
    parser.add_argument("--test-categories", nargs="+", default=None, help="default: all")
    parser.add_argument("--test-references", type=int, default=config.VLM["test_references"])
    parser.add_argument("--checkpoint", type=Path, default=None, help="trained LoRA folder (with state.pt) to reuse")
    parser.add_argument("--shots", type=int, choices=(0, 1, 2, 4), default=1)
    parser.add_argument("--embedding", choices=("clip", "dino"),
                        help="use this encoder for all segmentation features (default: original SAM image + CLIP reference inputs)")
    parser.add_argument("--mask-head", choices=("sam", "dino", "clip", "clip-patches"), default="sam")
    parser.add_argument("--no-seg", action="store_true", help="disable Qwen conditioning in the mask head")
    parser.add_argument("--multiscale", action="store_true")
    args = parser.parse_args()

    cfg = dict(config.VLM, steps=args.steps, test_references=args.test_references)
    test = args.test or ("mvtec" if args.train == "visa" else "visa")
    settings = dict(cfg, train=args.train, test=test, use_reference=not args.no_reference, use_type=not args.no_type)
    if args.shots != 1 or args.mask_head != "sam" or args.multiscale:
        # Older runs recorded "clip" for the learned ViT-B/16 head.
        head = {"sam": "sam", "dino": "dino", "clip": "clip_query", "clip-patches": "clip_patches"}[args.mask_head]
        settings.update(shots=args.shots, mask_head=head, multiscale=args.multiscale)
    if args.embedding:
        settings["embedding"] = args.embedding
    if args.no_seg:
        settings["mask_use_seg"] = False
    if args.train_categories or args.test_categories:
        assert not set(args.train_categories or []) & set(args.test_categories or []), "A category is in both lists."
        settings.update(train_categories=args.train_categories, test_categories=args.test_categories)
    if args.checkpoint:
        settings.update(checkpoint=str(args.checkpoint))
    run = config.RUNS / args.name
    run.mkdir(parents=True, exist_ok=True)
    if (run / "config.json").exists():
        assert json.loads((run / "config.json").read_text()) == settings, "Settings differ from the existing run."
    (run / "config.json").write_text(json.dumps(settings, indent=2))

    records = {k: load_records(k, settings.get("embedding", "clip")) for k in ("visa", "mvtec")}
    types = {k: defect_types(k, records[k]) for k in records}
    pools = {k: category_pools(records[k]) for k in records}
    keep = lambda pool, chosen: {c: pool[c] for c in (chosen or pool)}
    train_pools, test_pools = keep(pools[args.train], args.train_categories), keep(pools[test], args.test_categories)
    test_table, mask_table = build_pairs(train_pools, test_pools, records[test], cfg["seed"],
                                         cfg["test_references"], cfg["mask_refs_per_defect"],
                                         cfg["mask_healthy_per_category"])
    test_table = inference_references(test_table, test_pools, args.shots, cfg["seed"])
    save_pairs(run / "pairs.npz", test_table, mask_table, args.train, test)
    categories = list(train_pools)
    print(f"train on {args.train}: {len(categories)} categories · test on {test}: {len(test_table['query'])} pairs")
    if args.checkpoint:   # link the trained LoRA into the run folder; nothing is trained
        state = torch.load(args.checkpoint / "state.pt", map_location="cpu", weights_only=False)
        step = state["step"]
        if state.get("log"):
            write_csv(run / "train_log.csv", state["log"])
        link = run / f"checkpoint_{step}"
        if not link.exists():
            link.symlink_to(args.checkpoint.resolve(), target_is_directory=True)
        print(f"Using the LoRA of {args.checkpoint} (step {step}). Next: run_vlm.py --name", args.name)
        return
    if args.steps == 0:
        print("No training (zero-shot). Next: run_vlm.py --name", args.name)
        return

    last = last_checkpoint(run)
    vlm = AnomalyVLM(records, types, cfg, settings["use_reference"], settings["use_type"],
                     checkpoint=run / f"checkpoint_{last}" if last else None)
    trainable = vlm.trainable_parameters()
    optimizer = torch.optim.AdamW(trainable, lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: min(1, (s + 1) / cfg["warmup_steps"]))
    rng = seed_run(cfg["seed"])
    log = []
    if last:   # continue exactly where the run stopped
        state = torch.load(run / f"checkpoint_{last}" / "state.pt", map_location="cuda", weights_only=False)
        optimizer.load_state_dict(state["optimizer"])
        schedule.load_state_dict(state["schedule"])
        restore_rng(rng, state)
        log = state["log"]
        print("Resumed from step", last)

    def draw(category, defective):
        """One training pair: a query and a random healthy reference that is not the query."""
        p = train_pools[category]
        queries = p["defect"] if defective else np.concatenate([p["healthy_test"], p["reference"]])
        query = int(rng.choice(queries))
        reference = int(rng.choice(p["reference"][p["reference"] != query]))
        named = bool(rng.random() >= cfg["unnamed_share"])
        return category, query, reference, named

    started = time.time()
    for step in range(last + 1, args.steps + 1):
        vlm.train()
        chosen = rng.choice(categories, cfg["pairs_per_step"], replace=False)
        items = [draw(c, bool((k + step) % 2)) for k, c in enumerate(chosen)]
        optimizer.zero_grad(set_to_none=True)
        step_loss, correct = 0.0, []
        # Gradients accumulate over small chunks, so one update uses all eight pairs.
        for j in range(0, len(items), cfg["train_chunk"]):
            part = items[j:j + cfg["train_chunk"]]
            loss, first = vlm.text_loss(args.train, part)
            share = len(part) / len(items)
            (loss.mean() * share).backward()
            truth = np.array([records[args.train][q]["label"] == "anomaly" for _, q, _, _ in part])
            step_loss += float(loss.detach().mean()) * share
            correct.append((vlm.yes_score(first) > 0).cpu().numpy() == truth)
        torch.nn.utils.clip_grad_norm_(trainable, cfg["clip_norm"])
        optimizer.step()
        schedule.step()
        log.append(dict(step=step, text_loss=step_loss, yes_no_accuracy=float(np.concatenate(correct).mean())))

        if step % 25 == 0:
            recent = log[-25:]
            print(f"step {step:4d} · text loss {np.mean([r['text_loss'] for r in recent]):.3f} · "
                  f"training Yes/No {100 * np.mean([r['yes_no_accuracy'] for r in recent]):5.1f}% · "
                  f"{(time.time() - started) / 60:.1f} min", flush=True)
        if step % cfg["save_every"] == 0 or step == args.steps:
            write_csv(run / "train_log.csv", log)
            folder = run / f"checkpoint_{step}"
            vlm.save(folder)
            torch.save(dict(step=step, optimizer=optimizer.state_dict(), schedule=schedule.state_dict(), log=log,
                            **rng_state(rng)), folder / "state.pt")
    print("Done. Next: run_vlm.py --name", args.name)


if __name__ == "__main__":
    main()
