"""Supervised mask logits from query CLIP patches, reference evidence and an optional Qwen prompt."""
import math

import torch
from torch import nn
from torch.nn import functional as F


class QueryPatchHead(nn.Module):
    def __init__(self, seg_width, use_seg, patch_width=1024):
        super().__init__()
        self.direction = nn.Sequential(nn.LayerNorm(seg_width), nn.Linear(seg_width, 2 * patch_width))
        self.shared_prompt = None if use_seg else nn.Parameter(torch.zeros(seg_width))
        self.bias = nn.Parameter(torch.zeros(()))

    def new_parameters(self):
        return list(self.parameters())

    def forward(self, query, residual, valid, area, seg):
        prompt = seg if self.shared_prompt is None else self.shared_prompt.expand(len(query), -1)
        query_weight, residual_weight = self.direction(prompt).chunk(2, dim=-1)
        score = ((query * query_weight[:, None]).sum(-1) + (residual * residual_weight[:, None]).sum(-1))
        grid = math.isqrt(query.shape[1])
        correction = (score * valid).reshape(len(query), 1, grid, grid)
        correction = F.interpolate(correction, size=area.shape[-2:], mode="bilinear", align_corners=False)
        return area + correction[:, 0] + self.bias
