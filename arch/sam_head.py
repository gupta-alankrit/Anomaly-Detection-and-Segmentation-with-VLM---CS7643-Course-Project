"""The mask branch: SAM's mask decoder, prompted by the VLM and by CLIP.

SAM ViT-B's image encoder is frozen (its features are cached). A copy of its mask decoder is trained.
The decoder receives
  * a sparse prompt: the VLM's <SEG> state, projected to 256 numbers            (switch: use_seg)
  * a dense prompt:  the anomaly map, through SAM's own mask-input layers        (switch: use_map)
                     plus, optionally, the CLIP difference features              (switch: use_residual)
"""
import copy
import json
import math
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from torch import nn

from config import DATA_ROOTS, SAM_CACHE


class FeaturePrompt(nn.Module):
    """CLIP difference features [B,1369,layers,1024] -> an addition to SAM's dense prompt [B,256,64,64]."""

    def __init__(self, layers=4, width=1024, small=64, dropout=0.1):
        super().__init__()
        self.residual = nn.ModuleList([nn.Linear(width, small) for _ in range(layers)])
        self.mix = nn.Sequential(nn.GELU(), nn.Dropout(dropout), nn.Linear(small * layers, 256), nn.GELU(),
                                 nn.Linear(256, 256))
        # Starts at zero, so at step 0 the head behaves as if the features were absent.
        nn.init.zeros_(self.mix[-1].weight)
        nn.init.zeros_(self.mix[-1].bias)

    def forward(self, residual, valid):
        per_layer = [project(residual[:, :, k]) for k, project in enumerate(self.residual)]
        x = self.mix(torch.cat(per_layer, -1)) * valid[..., None]
        g = math.isqrt(x.shape[1])
        x = x.transpose(1, 2).reshape(len(x), 256, g, g)
        return F.interpolate(x, size=(64, 64), mode="bilinear", align_corners=False)


class MaskHead(nn.Module):
    def __init__(self, sam, use_seg=True, use_map=True, use_residual=True, layers=4, feature_width=64,
                 feature_dropout=0.1, seg_width=2048, dino_decoder=False, patch_image=False):
        super().__init__()
        self.use_seg, self.use_map = use_seg, use_map
        self.features = FeaturePrompt(layers, small=feature_width, dropout=feature_dropout) if use_residual else None
        if use_map:
            self.map_input = copy.deepcopy(sam.prompt_encoder.mask_embed).requires_grad_(True)
            self.gain = nn.Parameter(torch.tensor(4.0))
        else:   # SAM's own "no mask given" embedding
            self.no_map = nn.Parameter(sam.prompt_encoder.no_mask_embed.weight.detach().clone().reshape(1, 256, 1, 1))
        if use_seg:
            self.project = nn.Sequential(nn.LayerNorm(seg_width), nn.Linear(seg_width, 1024), nn.GELU(),
                                         nn.Linear(1024, 256))
        else:   # one learned prompt for every image, starting from SAM's "not a point" embedding
            self.token = nn.Parameter(sam.prompt_encoder.not_a_point_embed.weight.detach().clone().reshape(1, 256))
        self.image_proj = nn.Conv2d(1024, 256, 1) if patch_image else None
        self.dino_decoder = dino_decoder
        if dino_decoder:
            from arch.dino_mask_head import DinoSpatialDecoder
            self.decoder = DinoSpatialDecoder(in_channels=256, condition_dim=256)
        else:
            self.decoder = copy.deepcopy(sam.mask_decoder).requires_grad_(True)
        self.register_buffer("position", sam.get_image_wide_positional_embeddings().detach().clone())

    def new_parameters(self):
        """New prompt parameters get the larger rate. Both decoders use the decoder rate."""
        decoder_rate = {id(p) for p in self.decoder.parameters()}
        if self.use_map:
            decoder_rate |= {id(p) for p in self.map_input.parameters()}
        return [p for p in self.parameters() if id(p) not in decoder_rate]

    def forward(self, image, seg, area, features=None):
        """image [B,256,64,64] SAM features, seg [B,2048], area [B,256,256] scaled anomaly map,
        features = (residual, valid) -> mask logits [B,256,256]."""
        if self.image_proj is not None:
            image = F.interpolate(self.image_proj(image), (64, 64), mode="bilinear", align_corners=False)
        n = len(image)
        sparse = self.project(seg) if self.use_seg else self.token.expand(n, -1)
        dense = self.map_input(self.gain * area[:, None]) if self.use_map else self.no_map.expand(n, -1, 64, 64)
        if self.features is not None:
            dense = dense + self.features(*features)
        if self.dino_decoder:
            return self.decoder.decode(image + dense, sparse, area.shape[-2:])[:, 0]
        masks, _ = self.decoder(image_embeddings=image, image_positional_embeddings=self.position.expand(n, -1, -1, -1),
                                sparse_prompt_embeddings=sparse[:, None, None], dense_prompt_embeddings=dense,
                                multimask_output=False)
        return masks[:, 0, 0]


def mask_loss(logits, truth, bce_weight=2.0, dice_weight=0.5, defect_pixel_weight=5.0):
    """bce_weight x pixel BCE (defect pixels weighted more) + dice_weight x Dice.

    Dice is computed only on images that have a defect; healthy images are handled by the BCE.
    """
    bce = F.binary_cross_entropy_with_logits(logits, truth, pos_weight=torch.tensor(defect_pixel_weight, device=logits.device))
    p = torch.sigmoid(logits)
    has_defect = truth.flatten(1).any(1)
    dice = 1 - (2 * (p * truth).flatten(1).sum(1) + 1) / (p.flatten(1).sum(1) + truth.flatten(1).sum(1) + 1)
    dice = dice[has_defect].mean() if has_defect.any() else logits.sum() * 0
    return bce_weight * bce + dice_weight * dice, float(bce), float(dice)


def sam_input(dataset, image_path):
    """Query padded right/bottom to a square and resized to 1024, so the mask grid matches the stored masks."""
    with Image.open(DATA_ROOTS[dataset] / image_path) as im:
        im = im.convert("RGB")
        w, h = im.size
        im = ImageOps.expand(im, (0, 0, max(w, h) - w, max(w, h) - h)).resize((1024, 1024), Image.Resampling.BICUBIC)
    x = torch.from_numpy(np.asarray(im).copy()).permute(2, 0, 1).float() / 255
    return (x - torch.tensor([.485, .456, .406])[:, None, None]) / torch.tensor([.229, .224, .225])[:, None, None]


def sam_features(sam, dataset, records, rows, batch=8, device="cuda"):
    """SAM image features [rows of the dataset, 256, 64, 64], computed once and kept on disk."""
    folder = SAM_CACHE[dataset]
    folder.mkdir(parents=True, exist_ok=True)
    if not (folder / "embedding.npy").exists():
        np.lib.format.open_memmap(folder / "embedding.npy", mode="w+", dtype="float16", shape=(len(records), 256, 64, 64))
        np.save(folder / "done.npy", np.zeros(len(records), bool))
        (folder / "config.json").write_text(json.dumps(dict(rows=len(records), note="rows follow the manifest; done.npy marks filled rows")))
    bank = np.load(folder / "embedding.npy", mmap_mode="r+")
    done = np.load(folder / "done.npy")
    need = [int(q) for q in np.unique(rows) if not done[q]]
    started = time.time()
    for j in range(0, len(need), batch):
        part = need[j:j + batch]
        with torch.inference_mode():
            e = sam.get_image_embeddings(torch.stack([sam_input(dataset, records[i]["image"]) for i in part]).to(device))
        bank[part] = e.half().cpu().numpy()
        done[part] = True
        if (j // batch + 1) % 50 == 0 or j + batch >= len(need):
            bank.flush()
            np.save(folder / "done.npy", done)
            print(f"SAM features, {dataset}: {min(j + batch, len(need))}/{len(need)} · {(time.time() - started) / 60:.1f} min", flush=True)
    return bank
