"""Comparison of query and reference patches with frozen CLIP ViT-L/14 features (37 x 37 patches at 518 px).

The features are cached by cache_clip_features.py. For every query patch we find the most similar
reference patch (cosine similarity), per layer. This gives
  * the anomaly map:        1 - similarity, averaged over the layers (no training involved),
  * the difference features: query patch minus its nearest reference patch (the "backbone features").
"""
import numpy as np
import torch
import torch.nn.functional as F

from config import CLIP_CACHE

GRID = 37


def fetch(bank, rows, device="cuda"):
    """Rows of a memory-mapped array as a tensor (read in sorted order, returned in the given order)."""
    order = np.argsort(rows)
    block = np.asarray(bank[np.asarray(rows)[order]])
    return torch.from_numpy(block[np.argsort(order)]).to(device)


class PatchComparison:
    def __init__(self, dataset, layers):
        folder = CLIP_CACHE[dataset]
        assert (folder / "complete.json").exists(), f"Run cache_clip_features.py --dataset {dataset} first."
        self.layers = [np.load(folder / f"layer_{l:02d}.npy", mmap_mode="r") for l in layers]
        self.valid = np.load(folder / "valid.npy", mmap_mode="r")       # cells inside the photo (not padding)
        self.mask256 = np.load(folder / "mask_256.npy", mmap_mode="r")  # ground-truth masks

    @torch.no_grad()
    def compare(self, queries, references):
        """Returns residual [n,1369,layers,1024], valid [n,1369] and the distance map [n,1369]."""
        residual, distance = [], 0
        for bank in self.layers:
            q = F.normalize(fetch(bank, queries).float(), dim=-1)
            r = F.normalize(fetch(bank, references).float(), dim=-1)
            best, where = (q @ r.transpose(1, 2)).max(-1)
            distance = distance + (1 - best) / len(self.layers)
            residual.append(q - r.gather(1, where[..., None].expand_as(q)))
        return torch.stack(residual, 2), fetch(self.valid, queries), distance

    def maps(self, queries, references, batch=32):
        """For every pair, at 256 x 256: the raw anomaly map, and the version given to the mask head.

        The mask head's version is divided by the map's median inside the photo and log-scaled,
        so "typical" is 0 and a patch that stands out is positive, whatever the category.
        """
        raw, scaled = [], []
        resize = lambda z: F.interpolate(z.reshape(-1, 1, GRID, GRID).float(), size=(256, 256), mode="bilinear",
                                         align_corners=False)[:, 0].half().cpu()
        for j in range(0, len(queries), batch):
            _, keep, d = self.compare(queries[j:j + batch], references[j:j + batch])
            typical = torch.stack([x[k].median() for x, k in zip(d, keep)]).clamp_min(1e-6)
            lowest = torch.stack([x[k].min() for x, k in zip(d, keep)])
            scaled.append(resize(torch.log(d / typical[:, None] + 1e-6) * keep))
            raw.append(resize(torch.where(keep, d, lowest[:, None])))
        return torch.cat(raw), torch.cat(scaled)
