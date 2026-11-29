"""Frozen, batched multiscale patch matching with DINOv2 / dino.txt."""
import contextlib
import math
from collections.abc import Sequence
from typing import NamedTuple

import torch
import torch.nn.functional as F
import torchvision
from PIL import Image


class CompositePatchFeatures(NamedTuple):
    query_tokens: torch.Tensor
    residual: torch.Tensor
    dino_patches: torch.Tensor
    reference_distance: torch.Tensor


def _get_patch_size(model: torch.nn.Module) -> int:
    """Resolve the square patch size from a DinoTxt model or compatible wrapper."""
    for candidate in (
        model,
        getattr(model, "visual_model", None),
        getattr(getattr(model, "visual_model", None), "backbone", None),
        getattr(getattr(getattr(model, "visual_model", None), "backbone", None), "model", None),
    ):
        patch_size = getattr(candidate, "patch_size", None)
        if patch_size is not None:
            if isinstance(patch_size, (tuple, list)):
                if len(patch_size) != 2 or patch_size[0] != patch_size[1]:
                    raise ValueError(f"Expected square patch size, got {patch_size}")
                return int(patch_size[0])
            return int(patch_size)
    raise ValueError("Could not determine patch_size from the provided DINO model")


def _extract_patch_tokens(model: torch.nn.Module, images: torch.Tensor, patch_size: int) -> torch.Tensor:
    """Extract text-aligned patch tokens [B, N, D] from a DinoTxt model."""
    height, width = images.shape[-2:]
    expected_patches = (height // patch_size) * (width // patch_size)
    if hasattr(model, "get_visual_class_and_patch_tokens"):
        _, patch_tokens = model.get_visual_class_and_patch_tokens(images)
    elif hasattr(model, "encode_image_with_patch_tokens"):
        _, patch_tokens = model.encode_image_with_patch_tokens(images)
    else:
        raise ValueError(
            "Model must provide get_visual_class_and_patch_tokens or encode_image_with_patch_tokens"
        )
    if patch_tokens.shape[1] != expected_patches:
        raise ValueError(
            f"Visual encoder returned {patch_tokens.shape[1]} patch tokens, expected {expected_patches} "
            f"for input size {(height, width)} and patch_size {patch_size}"
        )
    return patch_tokens


def _multiscale_patch_tokens(
    model: torch.nn.Module,
    images: torch.Tensor,
    base_tokens: torch.Tensor,
    scales: tuple[int, ...],
    patch_size: int,
    input_dtype: torch.dtype,
) -> torch.Tensor:
    base_height, base_width = images.shape[-2:]
    base_grid = (base_height // patch_size, base_width // patch_size)
    features = []
    for scale in scales:
        if (scale, scale) == (base_height, base_width):
            features.append(base_tokens.float())
            continue
        scaled = F.interpolate(
            images.float(), size=(scale, scale), mode="bilinear", align_corners=False, antialias=True
        ).to(input_dtype)
        tokens = _extract_patch_tokens(model, scaled, patch_size)
        grid_height, grid_width = scale // patch_size, scale // patch_size
        spatial = tokens.transpose(1, 2).reshape(images.shape[0], -1, grid_height, grid_width)
        spatial = F.interpolate(spatial.float(), size=base_grid, mode="bilinear", align_corners=False)
        features.append(spatial.flatten(2).transpose(1, 2))
    return torch.stack(features, dim=2)  # [B, N, scales, embed_dim]


class CompositeFeatures(torch.nn.Module):
    """Extract aligned multiscale DINOv2 patches and match them to normal references."""

    def __init__(
        self,
        model: torch.nn.Module,
        preprocess: torchvision.transforms.Compose,
        device: str = "cpu",
        image_size: int = 336,
        scales: Sequence[int] = (336, 168, 84),
        weights: Sequence[float] | None = None,
    ):
        super().__init__()
        self.model = model
        self.patch_size = _get_patch_size(self.model)
        self.image_size = image_size
        self.device = device
        self.model.requires_grad_(False)
        self.model.to(device).eval()
        self.preprocess = preprocess

        if not isinstance(image_size, int) or isinstance(image_size, bool) or image_size <= 0 or image_size % self.patch_size:
            raise ValueError(f"image_size ({image_size}) must be a positive multiple of patch_size ({self.patch_size})")

        self.scales = tuple(scales)
        self.weights = tuple(weights) if weights is not None else (1.0,) * len(self.scales)
        if not self.scales or any(
            not isinstance(scale, int) or isinstance(scale, bool) or scale <= 0
            or scale > self.image_size
            or scale % self.patch_size != 0
            for scale in self.scales
        ):
            raise ValueError(
                f"Scales must be positive, no larger than image_size ({self.image_size}), "
                f"and divisible by patch_size ({self.patch_size})"
            )
        if (
            len(self.weights) != len(self.scales)
            or any(not math.isfinite(weight) or weight < 0 for weight in self.weights)
            or not any(self.weights)
        ):
            raise ValueError("Provide one finite non-negative weight per scale, with at least one positive weight")

    def train(self, mode: bool = True):
        """Keep the frozen DINO encoder in eval mode even when the parent model enters train()."""
        super().train(mode)
        self.model.eval()
        return self

    @torch.no_grad()
    def forward(
        self,
        query_imgs: Sequence[Image.Image],
        ref_imgs: Sequence[Sequence[Image.Image]],
    ) -> CompositePatchFeatures:
        """Return base tokens and residuals, text-aligned multiscale patches, and reference distances."""
        batch_size = len(query_imgs)
        if not batch_size or len(ref_imgs) != batch_size:
            raise ValueError("Provide a nonempty query batch and one reference list per query")

        counts = [len(refs) for refs in ref_imgs]
        images = [*query_imgs, *(image for refs in ref_imgs for image in refs)]
        first_param = next(self.model.parameters(), None)
        device = first_param.device if first_param is not None else torch.device(self.device)
        input_dtype = first_param.dtype if first_param is not None else torch.float32

        imgs = torch.stack([self.preprocess(image.convert("RGB")) for image in images]).to(device)
        use_autocast = device.type == "cuda" and input_dtype in (torch.bfloat16, torch.float16)
        autocast_ctx = torch.autocast(device_type=device.type, dtype=input_dtype) if use_autocast else contextlib.nullcontext()

        with autocast_ctx:
            tokens = _extract_patch_tokens(self.model, imgs.to(input_dtype), self.patch_size)
            patches = _multiscale_patch_tokens(self.model, imgs, tokens, self.scales, self.patch_size, input_dtype)

        tokens_f = tokens.float()
        xq = tokens_f[:batch_size]
        dino_patches = F.normalize(patches[:batch_size].float(), dim=-1)
        if not sum(counts):
            return CompositePatchFeatures(xq, torch.zeros_like(xq), dino_patches, dino_patches.new_zeros(xq.shape[:2]))

        weights = dino_patches.new_tensor(self.weights).sqrt().view(-1, 1)
        weighted_patches = F.normalize(patches.float(), dim=-1) * weights
        match = F.normalize(weighted_patches.flatten(2), dim=-1)
        max_refs = max(counts)
        num_patches, channels = xq.shape[1:]
        ref_match = match.new_zeros((batch_size, max_refs, num_patches, match.shape[-1]))
        ref_tokens = tokens_f.new_zeros((batch_size, max_refs, num_patches, channels))
        valid = torch.zeros((batch_size, max_refs), dtype=torch.bool, device=device)
        offset = batch_size
        for index, count in enumerate(counts):
            ref_match[index, :count] = match[offset:offset + count]
            ref_tokens[index, :count] = tokens_f[offset:offset + count]
            valid[index, :count] = True
            offset += count

        sim = torch.einsum("bnd,bkmd->bnkm", match[:batch_size], ref_match)
        sim = sim.masked_fill(~valid[:, None, :, None], -torch.inf).flatten(2)
        best_sim, best = sim.max(dim=-1)
        xc = ref_tokens.flatten(1, 2).gather(1, best.unsqueeze(-1).expand(-1, -1, channels))
        has_refs = valid.any(dim=1, keepdim=True)
        distance = (1.0 - best_sim.float()).clamp(0.0, 2.0).masked_fill(~has_refs, 0.0)
        dx = torch.where(has_refs.unsqueeze(-1), (xq - xc).abs(), torch.zeros_like(xq))
        return CompositePatchFeatures(xq, dx, dino_patches, distance)
