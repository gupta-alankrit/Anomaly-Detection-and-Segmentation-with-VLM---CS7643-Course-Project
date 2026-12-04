import math

import torch
import torch.nn.functional as F
from torch import nn


def _group_count(channels: int, max_groups: int = 8) -> int:
    for groups in range(min(max_groups, channels), 0, -1):
        if channels % groups == 0:
            return groups
    return 1


def build_2d_sincos_pos_embed(
    height: int,
    width: int,
    dim: int,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
    temperature: float = 10000.0,
) -> torch.Tensor:
    """Return [1, dim, height, width] 2D sinusoidal positional embeddings."""
    if height <= 0 or width <= 0:
        raise ValueError(f"Grid dimensions must be positive, got ({height}, {width}).")
    if dim <= 0 or dim % 4 != 0:
        raise ValueError(f"Positional embedding dim must be a positive multiple of 4, got {dim}.")

    quarter_dim = dim // 4
    omega = torch.arange(quarter_dim, device=device, dtype=torch.float32) / quarter_dim
    omega = 1.0 / (temperature ** omega)

    y = torch.linspace(0.0, 1.0, steps=height, device=device, dtype=torch.float32) * (2.0 * math.pi)
    x = torch.linspace(0.0, 1.0, steps=width, device=device, dtype=torch.float32) * (2.0 * math.pi)
    grid_y, grid_x = torch.meshgrid(y, x, indexing="ij")

    out_y = grid_y.unsqueeze(-1) * omega
    out_x = grid_x.unsqueeze(-1) * omega

    pos = torch.cat((out_y.sin(), out_y.cos(), out_x.sin(), out_x.cos()), dim=-1)
    return pos.permute(2, 0, 1).unsqueeze(0).to(dtype=dtype)


class _UpConvBlock(nn.Module):
    """2x transposed-convolution upsampling stage with local spatial refinement."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        groups = _group_count(out_channels)
        self.block = nn.Sequential(
            nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2, bias=False),
            nn.GroupNorm(groups, out_channels),
            nn.GELU(),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(groups, out_channels),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class DinoSpatialDecoder(nn.Module):
    """Project a spatial feature grid, condition it with FiLM, and upsample to mask logits."""

    def __init__(self, in_channels, condition_dim, hidden_dim=128):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.seg_to_film = nn.Linear(condition_dim, 2 * hidden_dim)
        nn.init.zeros_(self.seg_to_film.weight)
        nn.init.zeros_(self.seg_to_film.bias)

        self.input_proj = nn.Sequential(
            nn.Conv2d(in_channels, hidden_dim, kernel_size=1, bias=False),
            nn.GroupNorm(_group_count(hidden_dim), hidden_dim),
            nn.GELU(),
        )

        # 4x stride-2 upsampling stages (16x total, e.g. 24x24 -> 384x384).
        c1 = max(hidden_dim // 2, 16)
        c2 = max(hidden_dim // 4, 16)
        c3 = max(hidden_dim // 8, 16)
        c4 = max(hidden_dim // 8, 16)
        self.decoder = nn.Sequential(
            _UpConvBlock(hidden_dim, c1),
            _UpConvBlock(c1, c2),
            _UpConvBlock(c2, c3),
            _UpConvBlock(c3, c4),
        )
        self.out_conv = nn.Conv2d(c4, 1, kernel_size=1)
        nn.init.constant_(self.out_conv.bias, -2.0)

    def decode(self, spatial, seg_feat, target_size):
        grid_h, grid_w = spatial.shape[-2:]
        x = self.input_proj(spatial)
        pos = build_2d_sincos_pos_embed(grid_h, grid_w, self.hidden_dim, device=x.device, dtype=x.dtype)
        x = x + pos

        gamma, beta = self.seg_to_film(seg_feat).to(dtype=x.dtype).chunk(2, dim=-1)
        x = x * (1.0 + gamma[:, :, None, None]) + beta[:, :, None, None]

        logits = self.out_conv(self.decoder(x)).float()
        if logits.shape[-2:] != target_size:
            logits = F.interpolate(logits, size=target_size, mode="bilinear", align_corners=False)
        return logits


class DinoMaskHead(DinoSpatialDecoder):
    """Decode DINOv2/dino.txt patch features and VLM <SEG> state into masks via a transposed-conv decoder."""

    def __init__(
        self,
        llm_dim: int,
        dino_dim: int,
        scale_weights: tuple[float, ...],
        hidden_dim: int = 128,
    ):
        if not scale_weights:
            raise ValueError("scale_weights must be non-empty.")
        if hidden_dim < 16 or hidden_dim % 4 != 0:
            raise ValueError(f"hidden_dim must be >= 16 and divisible by 4, got {hidden_dim}.")

        super().__init__(dino_dim + len(scale_weights) + 1, hidden_dim, hidden_dim)
        self.num_scales = len(scale_weights)
        weights = torch.tensor(scale_weights, dtype=torch.float32)
        self.register_buffer("scale_weights", weights / weights.sum(), persistent=False)

        # Project VLM <SEG> hidden state into text-direction delta and decoder FiLM conditioning.
        self.seg_proj = nn.Sequential(
            nn.LayerNorm(llm_dim),
            nn.Linear(llm_dim, hidden_dim),
            nn.GELU(),
        )
        self.seg_to_text = nn.Linear(hidden_dim, dino_dim)
        nn.init.normal_(self.seg_to_text.weight, std=1e-3)
        nn.init.zeros_(self.seg_to_text.bias)

    def forward(
        self,
        dino_patches: torch.Tensor,
        adapted_text: torch.Tensor,
        reference_distance: torch.Tensor,
        seg_hidden: torch.Tensor,
        grid_size: tuple[int, int],
        target_size: tuple[int, int],
    ) -> torch.Tensor:
        """Convert [B, patches, scales, dino_dim] features into [B, 1, H, W] mask logits."""
        batch_size, num_patches = dino_patches.shape[:2]
        grid_h, grid_w = grid_size
        if grid_h * grid_w != num_patches:
            raise ValueError(
                f"grid_size {grid_size} ({grid_h * grid_w} patches) does not match "
                f"dino_patches patch count {num_patches}."
            )

        seg_feat = self.seg_proj(seg_hidden.to(dtype=self.seg_proj[0].weight.dtype))
        text_delta = self.seg_to_text(seg_feat).float()
        text_direction = adapted_text[:, 1].float() - adapted_text[:, 0].float()
        direction = F.normalize(text_direction + text_delta, dim=-1)

        dino_patches_f = dino_patches.float()
        patches = (dino_patches_f * self.scale_weights[None, None, :, None]).sum(dim=2)
        text_sim = (dino_patches_f * direction[:, None, None, :]).sum(dim=-1)
        ref_dist = reference_distance.float().unsqueeze(-1)

        spatial = torch.cat((patches, text_sim, ref_dist), dim=-1)
        spatial = spatial.transpose(1, 2).reshape(batch_size, -1, grid_h, grid_w)
        spatial = spatial.to(dtype=self.input_proj[0].weight.dtype)

        return self.decode(spatial, seg_feat, target_size)
