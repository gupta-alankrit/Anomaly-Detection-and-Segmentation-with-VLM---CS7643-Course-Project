"""Comparison of query and reference patches with cached CLIP or DINOv2 ViT-L/14 features (37 x 37 patches at 518 px).

The features are cached by cache_clip_features.py. For every query patch we find the most similar
reference patch (cosine similarity), per layer. This gives
  * the anomaly map:        1 - similarity, averaged over the layers (no training involved),
  * the difference features: query patch minus its nearest reference patch (the "backbone features").
"""
import numpy as np
import torch
import torch.nn.functional as F

from config import feature_cache

GRID = 37


def fetch(bank, rows, device="cuda"):
    """Rows of a memory-mapped array as a tensor (read in sorted order, returned in the given order)."""
    order = np.argsort(rows)
    block = np.asarray(bank[np.asarray(rows)[order]])
    return torch.from_numpy(block[np.argsort(order)]).to(device)


class PatchComparison:
    def __init__(self, dataset, layers, multiscale=False, embedding="clip"):
        folder = feature_cache(dataset, embedding)
        assert (folder / "complete.json").exists(), f"Run cache_clip_features.py --dataset {dataset} --embedding {embedding} first."
        self.layers = [np.load(folder / f"layer_{l:02d}.npy", mmap_mode="r") for l in layers]
        self.extra_layers = []
        for size in (252, 140) if multiscale else ():
            extra = feature_cache(dataset, embedding, size)
            if not (extra / "complete.json").is_file():
                raise FileNotFoundError(f"Incomplete {embedding} cache at {extra}. Run cache_clip_features.py "
                                        f"--embedding {embedding} --dataset {dataset} --size {size}.")
            if (folder / "manifest.csv").read_bytes() != (extra / "manifest.csv").read_bytes():
                raise ValueError(f"Cache manifests differ: {extra / 'manifest.csv'} and {folder / 'manifest.csv'}")
            self.extra_layers.append([np.load(extra / f"layer_{l:02d}.npy", mmap_mode="r") for l in layers])
        self.valid = np.load(folder / "valid.npy", mmap_mode="r")       # cells inside the photo (not padding)
        self.mask256 = np.load(folder / "mask_256.npy", mmap_mode="r")  # ground-truth masks

    @torch.no_grad()
    def compare(self, queries, references, last_layer_only=False):
        """Returns residual [n,1369,layers,1024], valid [n,1369] and the distance map [n,1369]."""
        residual, distance = [], 0
        refs = np.asarray(references).reshape(len(queries), -1)
        layers = range(len(self.layers) - 1, len(self.layers)) if last_layer_only else range(len(self.layers))
        for layer in layers:
            bank = self.layers[layer]
            q = F.normalize(fetch(bank, queries).float(), dim=-1)
            if refs.shape[1] == 0:
                residual.append(torch.zeros_like(q))
                distance = torch.zeros_like(q[..., 0])
                continue
            # Search one reference at a time to bound the similarity matrix size.
            best = torch.full_like(q[..., 0], -torch.inf)
            nearest = torch.zeros_like(q)
            extras = self.extra_layers
            query_scales = [aligned_tokens(scale[layer], queries) for scale in extras]
            for rows in refs.T:
                r = F.normalize(fetch(bank, rows).float(), dim=-1)
                similarities = q @ r.transpose(1, 2)
                for scale, query in zip(extras, query_scales):
                    similarities += query @ aligned_tokens(scale[layer], rows).transpose(1, 2)
                value, where = (similarities / (1 + len(extras))).max(-1)
                better = value > best
                nearest = torch.where(better[..., None], r.gather(1, where[..., None].expand_as(q)), nearest)
                best = torch.maximum(best, value)
            distance = distance + (1 - best) / len(layers)
            residual.append(q - nearest)
        return torch.stack(residual, 2), fetch(self.valid, queries), distance

    def maps(self, queries, references, batch=32):
        """For every pair, at 256 x 256: the raw anomaly map, and the version given to the mask head.

        The mask head's version is divided by the map's median inside the photo and log-scaled,
        so "typical" is 0 and a patch that stands out is positive, whatever the category.
        """
        raw, scaled = [], []
        for j in range(0, len(queries), batch):
            _, keep, d = self.compare(queries[j:j + batch], references[j:j + batch])
            raw_batch, scaled_batch = resize_maps(d, keep, GRID)
            raw.append(raw_batch)
            scaled.append(scaled_batch)
        return torch.cat(raw), torch.cat(scaled)

def aligned_tokens(bank, rows):
    tokens = fetch(bank, rows).float()
    grid = int(tokens.shape[1] ** 0.5)
    spatial = tokens.transpose(1, 2).reshape(len(rows), -1, grid, grid)
    scaled = F.interpolate(spatial, size=(GRID, GRID), mode="bilinear", align_corners=False)
    return F.normalize(scaled.flatten(2).transpose(1, 2), dim=-1)


def resize_maps(distance, valid, grid):
    def resize(x):
        return F.interpolate(x.reshape(-1, 1, grid, grid).float(), size=(256, 256), mode="bilinear",
                             align_corners=False)[:, 0].half().cpu()

    typical = torch.stack([x[k].median() for x, k in zip(distance, valid)]).clamp_min(1e-6)
    lowest = torch.stack([x[k].min() for x, k in zip(distance, valid)])
    scaled = torch.log(distance.clamp_min(0) / typical[:, None] + 1e-6) * valid
    scaled = torch.where(distance.amax(1, keepdim=True) == 0, 0., scaled)
    return resize(torch.where(valid, distance, lowest[:, None])), resize(scaled)
