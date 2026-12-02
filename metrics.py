"""Every measure the pipeline reports, one function each.

Output of the pipeline          Measures
------------------------------  ---------------------------------------------------------------
Anomalous / normal label        i_auroc, label_accuracy, label_balanced_accuracy,
(the VLM's Yes/No)              label_precision_recall_f1, best_cut_balanced_accuracy
Written text                    rouge_l, type_exact_match
Mask                            p_aupr, p_auroc, dice, healthy_mask_area

Conventions: `label` is True for a defective image. `yes_score` is the VLM's Yes/No score; the model
answers Yes when it is positive (`says_yes`). Pixel measures pool the pixels of all given images, as in
AdaptCLIP's tables. `evaluate_group` applies the image and mask measures to one category and reference.
"""
import re

import numpy as np
import torch
from sklearn.metrics import roc_auc_score, roc_curve

MEASURES = ("p_aupr", "p_aupr_end_to_end", "p_auroc", "dice", "dice_end_to_end", "healthy_mask_area",
            "i_auroc", "i_auroc_mask", "i_auroc_both", "label_balanced_accuracy")


# ------------------------------------------------------------------ anomalous / normal label
def i_auroc(label, score):
    """Image-level AUROC: how well the score ranks defective images above healthy ones (no cut-off)."""
    return float(roc_auc_score(label, score))


def label_accuracy(label, says_yes):
    """Share of images whose Yes/No answer is right."""
    return float((says_yes == label).mean())


def label_balanced_accuracy(label, says_yes):
    """Mean of the share of healthy images answered No and the share of defective images answered Yes."""
    return float(((~says_yes[~label]).mean() + says_yes[label].mean()) / 2)


def label_precision_recall_f1(label, says_yes):
    """Precision, recall and F1 of the answer Yes (defect)."""
    true_yes = (says_yes & label).sum()
    precision = true_yes / max(1, says_yes.sum())
    recall = true_yes / max(1, label.sum())
    return float(precision), float(recall), float(2 * precision * recall / max(1e-9, precision + recall))


def best_cut_balanced_accuracy(label, score):
    """Balanced accuracy at the best possible cut-off. Uses the test labels, so it is an upper bound only."""
    fpr, tpr, _ = roc_curve(label, score)
    return float(((1 - fpr + tpr) / 2).max())


def rank_mean(first, second):
    """Combine two image scores by adding their ranks (each scaled to 0..1)."""
    ranks = lambda x: np.argsort(np.argsort(x)) / max(1, len(x) - 1)
    return ranks(first) + ranks(second)


# ------------------------------------------------------------------ written text
def words(text):
    return re.findall(r"[a-z]+", text.lower().replace("<seg>", ""))


def rouge_l(written, reference):
    """ROUGE-L F-measure: longest common word sequence of the two texts."""
    a, b = words(written), words(reference)
    if not a or not b:
        return 0.0
    table = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            table[i + 1][j + 1] = table[i][j] + 1 if x == y else max(table[i][j + 1], table[i + 1][j])
    common = table[-1][-1]
    if common == 0:
        return 0.0
    precision, recall = common / len(a), common / len(b)
    return 2 * precision * recall / (precision + recall)


def type_exact_match(written, reference):
    """True when the written defect type has exactly the words of the dataset's label."""
    return words(written) == words(reference)


# ------------------------------------------------------------------ mask
@torch.inference_mode()
def _pixel_curve(score, truth):
    """Per distinct score, from the highest down: defect pixels found so far, and pixels marked so far."""
    score = score.flatten().double()
    score, order = score.sort(descending=True)
    hits = truth.flatten()[order].double().cumsum(0)
    last = torch.cat((score[1:] != score[:-1], torch.ones(1, dtype=torch.bool, device=score.device))).nonzero().flatten()
    return hits[last], (last + 1).double()


@torch.inference_mode()
def p_aupr(score, truth):
    """Pixel-level area under the precision-recall curve (average precision), on the GPU.

    Same value as sklearn's average_precision_score, which is too slow for tens of millions of pixels.
    """
    hits, marked = _pixel_curve(score, truth)
    gain = torch.diff(hits, prepend=hits.new_zeros(1))
    return float((gain * hits / marked).sum() / hits[-1])


@torch.inference_mode()
def p_auroc(score, truth):
    """Pixel-level AUROC, on the GPU."""
    hits, marked = _pixel_curve(score, truth)
    positives = hits[-1]
    negatives = marked[-1] - positives
    tpr = torch.cat((hits.new_zeros(1), hits / positives))
    fpr = torch.cat((hits.new_zeros(1), (marked - hits) / negatives))
    return float(torch.trapezoid(tpr, fpr))


@torch.inference_mode()
def dice(mask, truth):
    """Dice overlap of predicted and true mask, per image [n]."""
    overlap = (mask & truth).flatten(1).sum(1).float()
    size = (mask.flatten(1).sum(1) + truth.flatten(1).sum(1)).clamp_min(1)
    return (2 * overlap / size).cpu().numpy()


@torch.inference_mode()
def healthy_mask_area(mask):
    """Share of the image that is marked, averaged over the given (healthy) images."""
    return float(mask.flatten(1).float().mean())


def end_to_end(score, says_yes):
    """The complete pipeline's mask score: emptied for every image the VLM answered No to."""
    return torch.where(says_yes[:, None, None], score, score.min())


# ------------------------------------------------------------------ one category, one reference
@torch.inference_mode()
def evaluate_group(score, cut, truth, label, yes_score):
    """All image and mask measures for the test images of one category with one reference.

    score [n,256,256]: mask logits or the raw anomaly map. cut: value above which a pixel is mask
    (None for the anomaly map, which has no natural cut). truth [n,256,256] bool. label [n] bool.
    """
    says_yes = yes_score > 0
    gated = end_to_end(score, torch.from_numpy(says_yes).to(score.device))
    peak = score.flatten(1).amax(1).float().cpu().numpy()   # the mask's own image score
    result = dict(
        p_aupr=p_aupr(score, truth), p_aupr_end_to_end=p_aupr(gated, truth), p_auroc=p_auroc(score, truth),
        dice=np.nan, dice_end_to_end=np.nan, healthy_mask_area=np.nan,
        i_auroc=i_auroc(label, yes_score), i_auroc_mask=i_auroc(label, peak),
        i_auroc_both=i_auroc(label, rank_mean(yes_score, peak)),
        label_balanced_accuracy=label_balanced_accuracy(label, says_yes))
    if cut is not None:
        mask = score > cut
        per_image = dice(mask[label], truth[label])
        result.update(dice=float(per_image.mean()), dice_end_to_end=float((per_image * says_yes[label]).mean()),
                      healthy_mask_area=healthy_mask_area(mask[~label]))
    return result
