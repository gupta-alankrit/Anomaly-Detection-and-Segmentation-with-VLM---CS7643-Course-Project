"""VisA and MVTec records, defect types and the fixed lists of (query, reference) pairs.

Row numbers always refer to `manifest.csv` in the dataset's CLIP feature cache, so a row
number identifies the image, its cached CLIP features, its SAM features and its mask.
"""
import csv

import numpy as np

from config import CLIP_CACHE, DATA_ROOTS

PAIR_KEYS = ("category", "query", "reference", "trial", "label")


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_records(dataset):
    """One dict per image: object, split (train/test), label (normal/anomaly), image, mask."""
    return read_csv(CLIP_CACHE[dataset] / "manifest.csv")


def defect_types(dataset, records):
    """image path -> defect type text. VisA: its annotation files. MVTec: the defect folder name."""
    if dataset == "mvtec":
        return {r["image"]: r["type"].replace("_", " ") for r in records if r["label"] == "anomaly"}
    types = {}
    for category in sorted({r["object"] for r in records}):
        for r in read_csv(DATA_ROOTS["visa"] / category / "image_anno.csv"):
            if r["label"] != "normal":
                types[r["image"]] = ", ".join(t.strip() for t in r["label"].split(","))
    return types


def category_pools(records):
    """Per category, the row numbers of: defective queries, healthy queries and healthy references.

    References are the dataset's training images (all healthy). Queries are its test images.
    """
    pools = {}
    for category in sorted({r["object"] for r in records}):
        rows = [(i, r) for i, r in enumerate(records) if r["object"] == category]
        pools[category] = dict(
            defect=np.array([i for i, r in rows if r["label"] == "anomaly"]),
            healthy_test=np.array([i for i, r in rows if r["label"] == "normal" and r["split"] == "test"]),
            reference=np.array([i for i, r in rows if r["label"] == "normal" and r["split"] == "train"]),
        )
    return pools


def build_pairs(train_pools, test_pools, test_records, seed, test_references, refs_per_defect, healthy_per_category):
    """Two fixed pair lists.

    test: every test image of the test dataset with `test_references` fixed random references
          (trial = which reference).
    mask: pairs of the training dataset used to train the mask head: every defective image with
          `refs_per_defect` random references, plus `healthy_per_category` healthy images.
    """
    rng = np.random.default_rng(seed)
    test, mask = [], []
    for category, p in test_pools.items():
        references = rng.choice(p["reference"], test_references, replace=False)
        queries = np.concatenate([p["healthy_test"], p["defect"]])
        for trial, reference in enumerate(references):
            test += [(category, int(q), int(reference), trial, int(test_records[q]["label"] == "anomaly"))
                     for q in queries]
    for category, p in train_pools.items():
        for q in p["defect"]:
            for reference in rng.choice(p["reference"], refs_per_defect, replace=False):
                mask.append((category, int(q), int(reference), -1, 1))
        healthy_pool = np.concatenate([p["healthy_test"], p["reference"]])
        healthy = rng.choice(healthy_pool, min(healthy_per_category, len(healthy_pool)), replace=False)
        for q in healthy:
            reference = rng.choice(p["reference"][p["reference"] != q])
            mask.append((category, int(q), int(reference), -1, 0))
    return as_table(test), as_table(mask)


def as_table(pairs):
    columns = list(zip(*pairs))
    return dict(category=np.array(columns[0]), query=np.array(columns[1]), reference=np.array(columns[2]),
                trial=np.array(columns[3]), label=np.array(columns[4], bool))


def save_pairs(path, test, mask, train, test_name):
    np.savez(path, **{f"test_{k}": v for k, v in test.items()}, **{f"mask_{k}": v for k, v in mask.items()},
             train=train, test=test_name)


def load_pairs(path):
    """Returns (test table, mask-training table)."""
    with np.load(path) as z:
        return tuple({k: z[f"{part}_{k}"] for k in PAIR_KEYS} for part in ("test", "mask"))


def inference_references(table, pools, shots, seed):
    """Anchor nested shot sets to the baseline trial's first reference."""
    if shots == 1:
        return table
    if shots == 0:
        table = {k: v[table["trial"] == 0] for k, v in table.items()}
    refs = np.empty((len(table["query"]), shots), dtype=np.int64)
    rng = np.random.default_rng(seed)
    if shots:
        for category, pool in pools.items():
            for trial in np.unique(table["trial"]):
                rows = (table["category"] == category) & (table["trial"] == trial)
                first = table["reference"][rows][0]
                others = pool["reference"][pool["reference"] != first]
                if len(others) < shots - 1:
                    raise ValueError(f"{category} has fewer than {shots} normal references")
                refs[rows] = [first, *rng.permutation(others)[:shots - 1]]
    return dict(table, reference=refs)
