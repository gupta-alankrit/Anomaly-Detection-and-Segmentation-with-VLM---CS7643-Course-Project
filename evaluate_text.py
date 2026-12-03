"""Measures of the VLM's two text outputs, from the file run_vlm.py wrote (no GPU needed).

    python evaluate_text.py --name visa_to_mvtec

Anomalous/normal label (all test images): I-AUROC, accuracy, balanced accuracy, precision, recall, F1.
Defect type (defective test images): exact match, and ROUGE-L between the written type and the dataset's
label. The measures themselves are defined in metrics.py. Each measure is computed per category and reference,
then averaged over categories; ± is the SD over references. Writes text_summary.csv.
"""
import argparse

import numpy as np

import config
from data.datasets import read_csv, write_csv
from metrics import (i_auroc, label_accuracy, label_balanced_accuracy, label_precision_recall_f1, rouge_l,
                     type_exact_match)

MEASURES = ("i_auroc", "label_accuracy", "label_balanced_accuracy", "label_precision", "label_recall", "label_f1",
            "type_exact_match", "type_rouge_l")


def group_measures(rows):
    label = np.array([r["label"] == "1" for r in rows])
    score = np.array([float(r["score"]) for r in rows])
    says_yes = score > 0
    precision, recall, f1 = label_precision_recall_f1(label, says_yes)
    typed = [r for r in rows if r["label"] == "1" and r["true_type"].strip()]
    return dict(
        i_auroc=i_auroc(label, score), label_accuracy=label_accuracy(label, says_yes),
        label_balanced_accuracy=label_balanced_accuracy(label, says_yes),
        label_precision=precision, label_recall=recall, label_f1=f1,
        type_exact_match=float(np.mean([type_exact_match(r["written"], r["true_type"]) for r in typed])) if typed else np.nan,
        type_rouge_l=float(np.mean([rouge_l(r["written"], r["true_type"]) for r in typed])) if typed else np.nan)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    args = parser.parse_args()
    run = config.RUNS / args.name
    scores = read_csv(run / "test_scores.csv")
    categories, trials = sorted({r["category"] for r in scores}), sorted({r["trial"] for r in scores})
    results = [dict(category=c, trial=t, **group_measures([r for r in scores if r["category"] == c and r["trial"] == t]))
               for c in categories for t in trials]
    print(f"{args.name} (%), mean ± SD over {len(trials)} references")
    print(f"{'Category':12}" + "".join(f"{m.replace('label_', '').replace('balanced_accuracy', 'bal_acc'):>17}" for m in MEASURES))
    summary = []
    for category in (*categories, "mean"):
        rows = [r for r in results if category in ("mean", r["category"])]
        a = 100 * np.array([[np.mean([r[m] for r in rows if r["trial"] == t]) for m in MEASURES] for t in trials])
        mean, sd = a.mean(0), a.std(0, ddof=1) if len(a) > 1 else np.zeros(len(MEASURES))
        summary.append(dict(category=category, **dict(zip(MEASURES, mean)), **{m + "_sd": v for m, v in zip(MEASURES, sd)}))
        print(f"{category:12}" + "".join(f"{v:10.1f} ± {e:4.1f}" for v, e in zip(mean, sd)))
    write_csv(run / "text_summary.csv", summary)


if __name__ == "__main__":
    main()
