"""Everything the mask head needs for a pair, gathered from the caches and from run_vlm.py's outputs.

Pairs are numbered in one list: the mask-training pairs (training dataset) first, then the test pairs
(test dataset). `batch(index)` returns the head's inputs and the true masks for those pair numbers.
"""
import json
import math

import numpy as np
import torch

from arch.clip_features import PatchComparison, fetch, resize_maps
import torch.nn.functional as F
from config import CLIP_CACHE
from arch.sam_head import sam_features
from data.datasets import PAIR_KEYS, load_pairs, load_records


class MaskInputs:
    def __init__(self, run, sam, layers, device="cuda"):
        assert (run / "complete.json").exists(), "Run run_vlm.py to the end first."
        settings = json.loads((run / "config.json").read_text())
        self.train, self.test, self.device = settings["train"], settings["test"], device
        records = {k: load_records(k, settings.get("embedding", "clip")) for k in (self.train, self.test)}

        test_table, mask_table = load_pairs(run / "pairs.npz")
        self.n_train = len(mask_table["query"])
        self.pair = {k: np.concatenate([mask_table[k], test_table[k]]) for k in PAIR_KEYS if k != "reference"}
        self.train_refs, self.test_refs = mask_table["reference"], test_table["reference"]
        self.train_pairs = np.arange(self.n_train)
        self.test_pairs = np.arange(self.n_train, len(self.pair["query"]))

        # From the VLM: <SEG> state and Yes/No score of every pair
        stores = [torch.load(run / f"{self.train}_mask_states.pt", weights_only=False),
                  torch.load(run / f"{self.test}_test_states.pt", weights_only=False)]
        assert len(stores[0]["state"]) == self.n_train and len(stores[1]["state"]) == len(self.test_pairs)
        self.seg = torch.stack([stores[0]["state"][n] for n in range(self.n_train)]
                               + [stores[1]["state"][n] for n in range(len(self.test_pairs))])
        self.yes_score = np.array([stores[0]["score"][n] for n in range(self.n_train)]
                                  + [stores[1]["score"][n] for n in range(len(self.test_pairs))])

        # Cached segmentation inputs
        self.query_head = settings.get("mask_head") == "clip_query"
        self.clip_inputs = None
        multiscale = settings.get("multiscale", False)
        if settings.get("mask_head") == "clip":
            from arch.clip_pipeline import ClipInputs
            self.clip_inputs = ClipInputs(records, multiscale, device)
            self.masks = {k: np.load(CLIP_CACHE[k] / "mask_256.npy", mmap_mode="r") for k in records}
            self.valid = {k: np.load(CLIP_CACHE[k] / "valid.npy", mmap_mode="r") for k in records}
            return
        self.embedding = settings.get("embedding")
        if sam is not None and self.embedding is None:
            self.sam = {self.train: sam_features(sam, self.train, records[self.train], self.pair["query"][self.train_pairs]),
                        self.test: sam_features(sam, self.test, records[self.test], self.pair["query"][self.test_pairs])}
        self.patches = {k: PatchComparison(k, layers, multiscale, self.embedding or "clip") for k in (self.train, self.test)}
        raw, scaled = zip(*(self.patches[self.dataset_of(index)].maps(self.pair["query"][index], self.refs(index))
                            for index in (self.train_pairs, self.test_pairs)))
        self.raw_map, self.scaled_map = torch.cat(raw), torch.cat(scaled)   # [pairs,256,256], float16, on the CPU

    def dataset_of(self, index):
        return self.train if index[0] < self.n_train else self.test

    def refs(self, index):
        if index[0] < self.n_train:
            return self.train_refs[index]
        return self.test_refs[index - self.n_train]

    def patch_scores(self, index):
        """The same scaled patch map passed as the dense map input to SAM."""
        return self.scaled_map[index].float().to(self.device)

    def raw(self, index):
        if self.clip_inputs is None:
            return self.raw_map[index].float().to(self.device)
        parts = []
        for start in range(0, len(index), 8):
            part = index[start:start + 8]
            (features, _, _), _ = self.batch(part, False)
            queries = self.pair["query"][part]
            valid = fetch(self.valid[self.dataset_of(part)], queries).reshape(-1, 1, 37, 37)
            valid = F.adaptive_max_pool2d(valid.float(), 14).flatten(1).bool()
            raw, _ = resize_maps(features.reference_distance, valid, 14)
            parts.append(raw)
        return torch.cat(parts).float().to(self.device)

    def truth(self, index):
        if self.clip_inputs is not None:
            return fetch(self.masks[self.dataset_of(index)], self.pair["query"][index])
        return fetch(self.patches[self.dataset_of(index)].mask256, self.pair["query"][index])

    def batch(self, index, with_features):
        """Returns (SAM features, <SEG> states, scaled anomaly maps, difference features or None), true masks."""
        dataset = self.dataset_of(index)
        queries = self.pair["query"][index]
        if self.clip_inputs is not None:
            features, text = self.clip_inputs.batch(dataset, queries, self.refs(index))
            return (features, text, self.seg[index].float().to(self.device)), self.truth(index).float()
        if self.query_head:
            matcher = self.patches[dataset]
            query = F.normalize(fetch(matcher.layers[-1], queries).float(), dim=-1)
            residual, valid, _ = matcher.compare(queries, self.refs(index), last_layer_only=True)
            inputs = (query, residual[:, :, 0], valid, self.patch_scores(index), self.seg[index].float().to(self.device))
            return inputs, self.truth(index).float()
        features = None
        if with_features:
            residual, valid, _ = self.patches[dataset].compare(queries, self.refs(index))
            features = (residual, valid)
        if self.embedding:
            patches = fetch(self.patches[dataset].layers[-1], queries).float()
            side = math.isqrt(patches.shape[1])
            image = F.normalize(patches, dim=-1).transpose(1, 2).reshape(len(queries), -1, side, side)
        else:
            image = fetch(self.sam[dataset], queries).float()
        inputs = (image, self.seg[index].float().to(self.device),
                  self.patch_scores(index), features)
        return inputs, self.truth(index).float()

    @torch.inference_mode()
    def predict(self, head, index, batch=32):
        """Mask logits [n,256,256] of the given pairs."""
        head.eval()
        if self.clip_inputs is not None:
            batch = min(batch, 8)
        with_features = getattr(head, "features", None) is not None
        parts = [head(*self.batch(index[j:j + batch], with_features)[0]) for j in range(0, len(index), batch)]
        return torch.cat(parts)

    def test_groups(self):
        """{(category, reference number): pair numbers} over the test pairs."""
        category, trial = self.pair["category"][self.test_pairs], self.pair["trial"][self.test_pairs]
        return {(c, int(t)): self.test_pairs[(category == c) & (trial == t)]
                for c in sorted(set(category)) for t in np.unique(trial)}
