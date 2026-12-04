"""Stage 2: run the trained VLM. Yes/No results on the test dataset, and the <SEG> states the mask head needs.

    python run_vlm.py --name visa_to_mvtec

Writes into results/final/<name>/:
    <test>_test_states.pt   Yes/No score, written text and <SEG> state of every test pair
    test_results.csv        Yes/No measures per category and reference
    test_scores.csv         one line per test pair
    generated.csv           what the model writes on its own, on a sample (skip with --no-text-check)
    <train>_mask_states.pt  the same pass on the mask-training pairs (skip with --test-only)
    complete.json           written at the end; train_mask.py and evaluate.py need it
"""
import argparse
import json
import re

import numpy as np

import config
from arch.vlm import AnomalyVLM
from data.datasets import defect_types, load_pairs, load_records, write_csv
from metrics import best_cut_balanced_accuracy, i_auroc, label_accuracy, label_balanced_accuracy
from train_vlm import last_checkpoint

MEASURES = ("label_balanced_accuracy", "healthy_no", "defect_yes", "i_auroc", "best_cut_balanced_accuracy",
            "label_accuracy")


def yes_no_measures(label, score):
    """label: True for defective. The model says Yes when score > 0."""
    says_yes = score > 0
    return dict(label_balanced_accuracy=label_balanced_accuracy(label, says_yes),
                healthy_no=float((~says_yes[~label]).mean()), defect_yes=float(says_yes[label].mean()),
                i_auroc=i_auroc(label, score), best_cut_balanced_accuracy=best_cut_balanced_accuracy(label, score),
                label_accuracy=label_accuracy(label, says_yes))


def text_check(vlm, dataset, pairs, per_category, seed):
    """Free generation on a sample: is the sentence well formed, the name repeated, <SEG> written, the type right."""
    rng = np.random.default_rng(seed)
    sample = []
    for category in sorted(set(pairs["category"])):
        rows = np.flatnonzero((pairs["category"] == category) & (pairs["trial"] == 0))
        for label in (False, True):
            group = rows[pairs["label"][rows] == label]
            sample += list(rng.choice(group, min(per_category // 2, len(group)), replace=False))
    pattern = re.compile(r"Yes\. This (.+?) has a defect(?:: (.+?))?\. <SEG>|No\. This (.+?) has no defect\.")
    result = []
    for named in (True, False):
        for n, name, written in vlm.write(dataset, pairs, sample, named):
            query, defective = int(pairs["query"][n]), bool(pairs["label"][n])
            found = pattern.fullmatch(written)
            said_yes = written.startswith("Yes")
            wrote = set(found.group(2).split(", ")) if found and found.group(2) else set()
            defect_type = vlm.types[dataset][vlm.records[dataset][query]["image"]] if defective else ""
            truth = set(defect_type.split(", ")) if defect_type else set()
            judged = bool(truth) and said_yes
            result.append(dict(
                category=pairs["category"][n], named=int(named), row=query, label=int(defective), generated=written,
                expected=vlm.answer(dataset, query, name).replace(vlm.cfg["seg_token"], "<SEG>"),
                well_formed=int(bool(found)), says_yes=int(said_yes),
                name_correct=int(bool(found) and (found.group(1) or found.group(3)) == name),
                seg=int("<SEG>" in written),
                type_exact=int(wrote == truth) if judged else "", type_overlap=int(bool(wrote & truth)) if judged else ""))
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--test-only", action="store_true", help="skip the mask-training pairs")
    parser.add_argument("--no-text-check", action="store_true")
    args = parser.parse_args()

    run = config.RUNS / args.name
    settings = json.loads((run / "config.json").read_text())
    train, test = settings["train"], settings["test"]
    cfg = dict(config.VLM, **{k: v for k, v in settings.items() if k in config.VLM})
    # Bound the number of images per generation batch for two- and four-shot prompts.
    train_batch = cfg["eval_batch"]
    if settings.get("shots", 1) > 1:
        cfg["eval_batch"] = max(1, cfg["eval_batch"] * 2 // (1 + settings["shots"]))
    records = {k: load_records(k, settings.get("embedding", "clip")) for k in ("visa", "mvtec")}
    types = {k: defect_types(k, records[k]) for k in records}
    test_table, mask_table = load_pairs(run / "pairs.npz")

    step = last_checkpoint(run)
    vlm = AnomalyVLM(records, types, cfg, settings.get("use_reference", True), settings.get("use_type", True),
                     checkpoint=run / f"checkpoint_{step}" if step else None, lora=bool(step))
    print("VLM from step", step if step else "0 (original model, zero-shot)")

    # Test dataset
    store = vlm.score_pairs(test, test_table, run / f"{test}_test_states.pt", f"{test} test", step)
    n_pairs = len(test_table["query"])
    score = np.array([store["score"][n] for n in range(n_pairs)])
    categories, trials = sorted(set(test_table["category"])), sorted(set(test_table["trial"]))
    results = []
    for category in categories:
        for trial in trials:
            index = np.flatnonzero((test_table["category"] == category) & (test_table["trial"] == trial))
            results.append(dict(category=category, trial=int(trial),
                                **yes_no_measures(test_table["label"][index], score[index])))
    write_csv(run / "test_results.csv", results)
    write_csv(run / "test_scores.csv", [dict(
        category=test_table["category"][n], trial=int(test_table["trial"][n]), row=int(test_table["query"][n]),
        reference=json.dumps(test_table["reference"][n].tolist()), label=int(test_table["label"][n]), score=score[n],
        seg_found=int(store["found"][n]), written=store["text"][n],
        true_type=types[test].get(records[test][test_table["query"][n]]["image"], "")) for n in range(n_pairs)])

    print(f"\n{test}, mean ± SD over {len(trials)} references (%)")
    print(f"{'Category':12} {'Label bal. acc.':>15} {'Healthy→No':>10} {'Defect→Yes':>10} {'I-AUROC':>12} {'Best-cut bound':>15} {'Label acc.':>10}")
    for category in (*categories, "mean"):
        rows = [r for r in results if category in ("mean", r["category"])]
        a = 100 * np.array([[np.mean([r[m] for r in rows if r["trial"] == t]) for m in MEASURES] for t in trials])
        m, s = a.mean(0), a.std(0, ddof=1) if len(a) > 1 else np.zeros(len(MEASURES))
        print(f"{category:12} {m[0]:9.1f} ± {s[0]:3.1f} {m[1]:10.1f} {m[2]:10.1f} {m[3]:6.1f} ± {s[3]:3.1f} {m[4]:15.1f} {m[5]:10.1f}")
    known = config.ADAPTCLIP.get((train, test))
    if known:
        print(f"AdaptCLIP, one reference: I-AUROC {known[0]}")

    if not args.no_text_check:
        texts = text_check(vlm, test, test_table, per_category=20, seed=cfg["seed"])
        write_csv(run / "generated.csv", texts)
        rate = lambda rows, key: 100 * float(np.mean([r[key] for r in rows])) if rows else float("nan")
        print(f"\n{'Name given':10} {'Well formed':>11} {'Name correct':>12} {'<SEG> if Yes':>12} {'Type exact':>10} {'Type overlap':>12}")
        for named in (1, 0):
            g = [r for r in texts if r["named"] == named]
            typed = [r for r in g if r["type_exact"] != ""]
            print(f"{'yes' if named else 'no':10} {rate(g, 'well_formed'):11.1f} {rate(g, 'name_correct'):12.1f} "
                  f"{rate([r for r in g if r['says_yes']], 'seg'):12.1f} {rate(typed, 'type_exact'):10.1f} "
                  f"{rate(typed, 'type_overlap'):12.1f}")

    if not args.test_only:
        cfg["eval_batch"] = train_batch
        vlm.score_pairs(train, mask_table, run / f"{train}_mask_states.pt", f"{train} mask-training", step)
        (run / "complete.json").write_text(json.dumps(dict(steps=step, test_pairs=n_pairs,
                                                           mask_pairs=len(mask_table["query"]))))
    print("Done:", run)


if __name__ == "__main__":
    main()
