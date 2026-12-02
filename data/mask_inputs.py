"""Everything the mask head needs for a pair, gathered from the caches and from run_vlm.py's outputs.

Pairs are numbered in one list: the mask-training pairs (training dataset) first, then the test pairs
(test dataset). `batch(index)` returns the head's inputs and the true masks for those pair numbers.
"""
import json

import numpy as np
import torch

from arch.clip_features import PatchComparison, fetch
from arch.sam_head import sam_features
from data.datasets import PAIR_KEYS, load_pairs, load_records


class MaskInputs:
    def __init__(self, run, sam, layers, device="cuda"):
        assert (run / "complete.json").exists(), "Run run_vlm.py to the end first."
        settings = json.loads((run / "config.json").read_text())
        self.train, self.test, self.device = settings["train"], settings["test"], device
        records = {k: load_records(k) for k in (self.train, self.test)}

        test_table, mask_table = load_pairs(run / "pairs.npz")
        self.n_train = len(mask_table["query"])
        self.pair = {k: np.concatenate([mask_table[k], test_table[k]]) for k in PAIR_KEYS}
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

        # From SAM and CLIP
        self.sam = {self.train: sam_features(sam, self.train, records[self.train], self.pair["query"][self.train_pairs]),
                    self.test: sam_features(sam, self.test, records[self.test], self.pair["query"][self.test_pairs])}
        self.clip = {k: PatchComparison(k, layers) for k in (self.train, self.test)}
        raw, scaled = zip(*(self.clip[self.dataset_of(index)].maps(self.pair["query"][index], self.pair["reference"][index])
                            for index in (self.train_pairs, self.test_pairs)))
        self.raw_map, self.scaled_map = torch.cat(raw), torch.cat(scaled)   # [pairs,256,256], float16, on the CPU

    def dataset_of(self, index):
        return self.train if index[0] < self.n_train else self.test

    def truth(self, index):
        return fetch(self.clip[self.dataset_of(index)].mask256, self.pair["query"][index])

    def batch(self, index, with_features):
        """Returns (SAM features, <SEG> states, scaled anomaly maps, difference features or None), true masks."""
        dataset = self.dataset_of(index)
        queries = self.pair["query"][index]
        features = None
        if with_features:
            residual, valid, _ = self.clip[dataset].compare(queries, self.pair["reference"][index])
            features = (residual, valid)
        inputs = (fetch(self.sam[dataset], queries).float(), self.seg[index].float().to(self.device),
                  self.scaled_map[index].float().to(self.device), features)
        return inputs, self.truth(index).float()

    @torch.inference_mode()
    def predict(self, head, index, batch=32):
        """Mask logits [n,256,256] of the given pairs."""
        head.eval()
        parts = [head(*self.batch(index[j:j + batch], head.features is not None)[0]) for j in range(0, len(index), batch)]
        return torch.cat(parts)

    def test_groups(self):
        """{(category, reference number): pair numbers} over the test pairs."""
        category, trial = self.pair["category"][self.test_pairs], self.pair["trial"][self.test_pairs]
        return {(c, int(t)): self.test_pairs[(category == c) & (trial == t)]
                for c in sorted(set(category)) for t in np.unique(trial)}
