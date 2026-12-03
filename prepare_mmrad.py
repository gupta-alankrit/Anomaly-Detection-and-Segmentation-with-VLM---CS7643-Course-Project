"""Index the extracted MMR-AD mvtec.zip and visa.zip for the FlawTrace launcher."""
import argparse
import csv
import io
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from config import DATA_ROOTS


def csv_text(fields, rows):
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue()


def visa_types(category):
    """Prefer the box annotations. Some additional images have labeled boxes in the text file."""
    types = {}
    for filename in ("bbox_annos.json", "text_annos.json"):
        for entry in json.loads((category / filename).read_text()):
            labels = dict.fromkeys(b["label"].strip() for b in entry.get("bboxes", []) if b["label"].strip())
            if labels:
                types.setdefault(Path(entry["name"]).stem, ", ".join(labels))
    return types


def index_dataset(source, dataset):
    dest = DATA_ROOTS[dataset].resolve()
    categories = sorted(p for p in (source / dataset).iterdir() if p.is_dir() and not p.name.startswith("."))
    expected = 15 if dataset == "mvtec" else 12
    if len(categories) != expected:
        raise ValueError(f"Expected {expected} categories under {source / dataset}, found {len(categories)}")
    files, split_rows = {}, []
    meta = {"train": {}, "test": {}}
    missing_types = total = 0
    for category in categories:
        cat = category.name
        labels = visa_types(category) if dataset == "visa" else {}
        anno_rows = []
        for split in meta.values():
            split[cat] = []
        for group in ("train_good", "test_good", "test"):
            anomalous = group == "test"
            split = "train" if group == "train_good" else "test"
            folder = category / group
            images = sorted(p for p in folder.glob("*/*" if anomalous else "*")
                            if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg"})
            if not images:
                raise ValueError(f"Missing images under {folder}")
            for image in images:
                path = os.path.relpath(image, dest)
                mask = ""
                defect = image.parent.name if anomalous else "good"
                if anomalous:
                    suffix = "_mask.png" if dataset == "mvtec" else ".png"
                    target = category / "ground_truth" / defect / (image.stem + suffix)
                    if not target.is_file():
                        raise FileNotFoundError(target)
                    mask = os.path.relpath(target, dest)
                if dataset == "mvtec":
                    meta[split][cat].append(dict(img_path=path, mask_path=mask, anomaly=int(anomalous),
                                                 specie_name=defect))
                else:
                    label = "anomaly" if anomalous else "normal"
                    split_rows.append(dict(object=cat, split=split, label=label, image=path, mask=mask))
                    description = labels.get(f"{defect}-{image.stem}", "") if anomalous else "normal"
                    missing_types += anomalous and not description
                    anno_rows.append(dict(image=path, label=description, mask=mask))
                total += 1
        if dataset == "visa":
            files[dest / cat / "image_anno.csv"] = csv_text(("image", "label", "mask"), anno_rows)
    if dataset == "mvtec":
        files[dest / "meta.json"] = json.dumps(meta, indent=2) + "\n"
    else:
        files[dest / "split_csv/1cls.csv"] = csv_text(("object", "split", "label", "image", "mask"), split_rows)
    print(f"{dataset}: {total} images in {len(categories)} categories, {missing_types} anomalies without a type")
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="folder containing the extracted mvtec/ and visa/ directories")
    args = parser.parse_args()
    files = {}
    for dataset in ("mvtec", "visa"):
        files.update(index_dataset(args.source.resolve(), dataset))
    for path, content in files.items():
        if path.exists() and path.read_text() != content:
            parser.exit(1, f"Existing metadata differs at {path}. Set FLAWTRACE_ROOT to a fresh directory.\n")
    for path, content in files.items():
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile("w", dir=path.parent, delete=False) as tmp:
                tmp.write(content)
            Path(tmp.name).replace(path)
    print("Metadata ready:", DATA_ROOTS["mvtec"].parent)


if __name__ == "__main__":
    main()
