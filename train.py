import argparse
import math
import os

import bitsandbytes as bnb
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from arch.model import ad_model
from arch.text_adapter import align_loss
from data.mmr_ad_dataset import MMRADDataset, mmr_ad_collate_fn

MASK_BCE_WEIGHT = 2.0
MASK_DICE_WEIGHT = 0.5


def soft_dice_loss(logits: torch.Tensor, targets: torch.Tensor, eps: float = 1.0) -> torch.Tensor:
    probs = torch.sigmoid(logits.float()).flatten(1)
    targets = targets.float().flatten(1)
    intersection = (probs * targets).sum(dim=1)
    denom = probs.sum(dim=1) + targets.sum(dim=1)
    dice = (2.0 * intersection + eps) / (denom + eps)
    return (1.0 - dice).mean()


def mask_loss_components(
    logits: torch.Tensor,
    targets: torch.Tensor,
    pos_weight: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    logits = logits.float()
    targets = targets.float()
    bce = F.binary_cross_entropy_with_logits(logits, targets, pos_weight=pos_weight)
    return bce, soft_dice_loss(logits, targets)


def sigmoid_focal_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    alpha: float = 0.75,
    gamma: float = 2.0,
) -> torch.Tensor:
    logits = logits.float()
    targets = targets.float()
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    probs = torch.sigmoid(logits)
    p_t = probs * targets + (1.0 - probs) * (1.0 - targets)
    alpha_t = alpha * targets + (1.0 - alpha) * (1.0 - targets)
    loss = alpha_t * ((1.0 - p_t) ** gamma) * bce
    return loss.mean()


def build_training_tokens(
    tokenizer,
    user_prompts: list[str],
    target_responses: list[str],
    device: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    full_ids_list = []
    labels_list = []

    for prompt, target in zip(user_prompts, target_responses, strict=True):
        messages = [{"role": "user", "content": prompt}]
        prompt_str = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        prompt_ids = tokenizer(prompt_str, add_special_tokens=False)["input_ids"]
        target_ids = tokenizer(target + tokenizer.eos_token, add_special_tokens=False)["input_ids"]

        full_ids_list.append(torch.tensor(prompt_ids + target_ids, dtype=torch.long))
        labels_list.append(torch.tensor([-100] * len(prompt_ids) + target_ids, dtype=torch.long))

    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id
    shape = (len(full_ids_list), max(seq.size(0) for seq in full_ids_list))
    input_ids = torch.full(shape, pad_id, dtype=torch.long)
    attention_mask = torch.zeros(shape, dtype=torch.long)
    labels = torch.full(shape, -100, dtype=torch.long)

    for row, (ids, target) in enumerate(zip(full_ids_list, labels_list, strict=True)):
        seq_len = ids.size(0)
        input_ids[row, :seq_len] = ids
        attention_mask[row, :seq_len] = 1
        labels[row, :seq_len] = target

    return input_ids.to(device), attention_mask.to(device), labels.to(device)


class AnomalyVLMTrainer:
    def __init__(
        self,
        model: ad_model,
        lr_vlm: float = 5e-5,
        lr_adapters: float = 1e-3,
        weight_decay: float = 0.01,
        max_grad_norm: float = 1.0,
        lambda_text: float = 1.0,
        lambda_bce: float = MASK_BCE_WEIGHT,
        lambda_dice: float = MASK_DICE_WEIGHT,
        lambda_align: float = 0.7,
        grad_accum_steps: int = 4,
        device: str = "cuda",
        *,
        total_optimizer_steps: int,
    ):
        self.model = model
        self.device = device
        self.max_grad_norm = max_grad_norm
        self.lambda_text = lambda_text
        self.lambda_bce = lambda_bce
        self.lambda_dice = lambda_dice
        self.lambda_align = lambda_align
        self.grad_accum_steps = grad_accum_steps
        self.tokenizer = model.vlm_backbone.tokenizer
        self.global_step = 0

        vlm_params = [p for p in model.vlm_backbone.parameters() if p.requires_grad]
        adapter_params = [
            p for p in (
                list(model.visual_residual_projector.parameters())
                + list(model.query_conditioned_text_adapter.parameters())
            )
            if p.requires_grad
        ]
        mask_params = [p for p in model.mask_head.parameters() if p.requires_grad]
        self.trainable_params = vlm_params + adapter_params + mask_params

        self.optimizer = bnb.optim.PagedAdamW8bit(
            [
                {"params": vlm_params, "lr": lr_vlm},
                {"params": adapter_params, "lr": lr_adapters},
                {"params": mask_params, "lr": lr_adapters},
            ],
            weight_decay=weight_decay,
        )
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=total_optimizer_steps, eta_min=1e-6
        )

    def compute_loss(self, output: dict, gt_masks: torch.Tensor, is_anomalous: torch.Tensor) -> tuple[torch.Tensor, dict]:
        ce_loss = output["vlm_out"]["loss"]
        bce, dice_loss = mask_loss_components(output["pred_masks"], gt_masks, pos_weight=torch.tensor([5.0], device=self.device))

        # Pooled query patch tokens [B, 1024] are already in patch-aligned dino.txt space
        pooled_proj = output["query_features"].mean(dim=1).float()
        a_loss = align_loss(pooled_proj, output["adapted_text"].float(), is_anomalous, scale=20)

        total_loss = (
            self.lambda_text * ce_loss
            + self.lambda_bce * bce
            + self.lambda_dice * dice_loss
            + self.lambda_align * a_loss
        )
        metrics = {
            "total": total_loss.item(),
            "ce": ce_loss.item(),
            "bce": bce.item(),
            "dice": dice_loss.item(),
            "align": a_loss.item(),
        }
        return total_loss, metrics

    def train_epoch(self, dataloader: DataLoader, epoch: int, save_dir: str | None = None, save_every_steps: int = 1000) -> dict:
        self.model.train()
        self.model.dino_model.eval()

        self.optimizer.zero_grad()
        running = {"total": 0.0, "ce": 0.0, "bce": 0.0, "dice": 0.0, "align": 0.0}
        pbar = tqdm(dataloader, desc=f"Epoch {epoch}", dynamic_ncols=True)

        for step, batch in enumerate(pbar, start=1):
            input_ids, attn_mask, labels = build_training_tokens(
                self.tokenizer, batch["user_prompts"], batch["target_responses"], self.device
            )
            gt_masks = batch["masks"].to(self.device)

            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                output = self.model(
                    query_img=batch["query_imgs"],
                    reference_imgs=batch["reference_imgs"],
                    category=batch["categories"],
                    input_ids=input_ids,
                    text_attention_mask=attn_mask,
                    labels=labels,
                    mask_target_size=(gt_masks.shape[-2], gt_masks.shape[-1]),
                )
                loss, metrics = self.compute_loss(output, gt_masks, batch["is_anomalous"].to(self.device))

            if not torch.isfinite(loss):
                print(f"\n[WARN] Non-finite loss at epoch {epoch} step {step}: {metrics}")
                self.optimizer.zero_grad()
                continue
            
            # Scale loss for gradient accumulation
            (loss / self.grad_accum_steps).backward()

            if step % self.grad_accum_steps == 0 or step == len(dataloader):
                torch.nn.utils.clip_grad_norm_(self.trainable_params, self.max_grad_norm)
                self.optimizer.step()
                self.scheduler.step()
                self.optimizer.zero_grad()
                self.global_step += 1

                if save_dir and self.global_step % save_every_steps == 0:
                    self.save_checkpoint(os.path.join(save_dir, f"step_{self.global_step}"))

            for k in running:
                running[k] += metrics[k]

            pbar.set_postfix(
                tot=f"{running['total'] / step:.3f}",
                ce=f"{running['ce'] / step:.3f}",
                bce=f"{running['bce'] / step:.3f}",
                dice=f"{running['dice'] / step:.3f}",
                align=f"{running['align'] / step:.3f}",
                max_p=f"{output['pred_masks'].float().sigmoid().max().item():.3g}",
                opt_step=self.global_step,
                mask_lr=f"{self.optimizer.param_groups[-1]['lr']:.2g}",
            )

        return {k: v / len(dataloader) for k, v in running.items()}

    def save_checkpoint(self, save_dir: str):
        os.makedirs(save_dir, exist_ok=True)
        # 1. Save LoRA + resized <SEG> embeddings
        self.model.vlm_backbone.save_adapters(os.path.join(save_dir, "vlm_adapters"))
        # 2. Save the trainable DINO/VLM adapters and mask head
        torch.save(
            {
                "visual_residual_projector": self.model.visual_residual_projector.state_dict(),
                "query_conditioned_text_adapter": self.model.query_conditioned_text_adapter.state_dict(),
                "mask_head": self.model.mask_head.state_dict(),
            },
            os.path.join(save_dir, "custom_heads.pt"),
        )


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data_root", type=str, default="data/MMR-AD")
    p.add_argument("--save_dir", type=str, default="checkpoints/visa_run1")
    p.add_argument("--batch_size", type=int, default=2)
    p.add_argument("--grad_accum_steps", type=int, default=4)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--k_shot", type=int, default=1)
    p.add_argument("--lr_vlm", type=float, default=5e-5)
    p.add_argument("--lr_adapters", type=float, default=1e-3)
    p.add_argument("--val_categories", nargs="+", default=["cashew", "pcb1"])
    return p.parse_args()


def main():
    args = parse_args()
    device = "cuda"


    # Note: VisA's 'test' split contains both normal and anomalous images (~1:1).
    # Normal references are still drawn from the 'train' split inside VisADataset.
    train_ds = MMRADDataset(
        root_dir=args.data_root,           # e.g. "data/MMR-AD"
        # subdatasets=["mvtec"],
        use_cot=True,
        exclude_subdatasets=["visa"],      # Keep VisA 100% held-out for eval
        k_shot=args.k_shot,
        mask_size=256,
        random_refs=True,
        strict=False,                      # Skip any single malformed entry instead of crashing
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        collate_fn=mmr_ad_collate_fn,
    )

    total_opt_steps = math.ceil(len(train_loader) / args.grad_accum_steps) * args.epochs

    model = ad_model(device=device)
    trainer = AnomalyVLMTrainer(
        model=model,
        lr_vlm=args.lr_vlm,
        lr_adapters=args.lr_adapters,
        grad_accum_steps=args.grad_accum_steps,
        total_optimizer_steps=total_opt_steps,
        device=device,
    )

    for epoch in range(1, args.epochs + 1):
        avg = trainer.train_epoch(train_loader, epoch, save_dir=args.save_dir, save_every_steps=1000)
        print(
            f"Epoch {epoch} done | total={avg['total']:.4f} "
            f"ce={avg['ce']:.4f} bce={avg['bce']:.4f} dice={avg['dice']:.4f}"
        )
        if epoch % 5 == 0 or epoch == args.epochs:
            trainer.save_checkpoint(os.path.join(args.save_dir, f"epoch_{epoch}"))


if __name__ == "__main__":
    main()
