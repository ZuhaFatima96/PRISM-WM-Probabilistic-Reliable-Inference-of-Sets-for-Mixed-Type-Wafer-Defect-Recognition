#!/usr/bin/env python3
"""Candidate sets with a guarantee (split conformal prediction) over the 38 real label combinations.

The model gives every map a probability for each of the 38 combinations. Instead of keeping only the top one,
we keep every combination above a cut-off. The cut-off is set on the validation maps so that the true combination
is inside the set for at least 1 - alpha of them, and conformal prediction guarantees the same on new maps.
A map with one combination in its set is decided automatically; the others go to an engineer with a short list.

For comparison, the same is done per label (8 separate yes/no questions), which is what you get without our
38-combination view: those sets are bigger and often contain combinations that cannot exist.

Usage: python conformal.py --cal runs/x/val_probs_tta.npz --test runs/x/probs_tta.npz
"""
import argparse

import numpy as np
import torch

from evaluate import combination_scores


def load(path, valid_sets):
    """Probability of each real combination for every map, plus the index of the true one."""
    d = np.load(path)
    count = torch.from_numpy(d["count_probs"]).double() if "count_probs" in d else None
    scores = combination_scores(torch.from_numpy(d["probs"]).double(), torch.from_numpy(valid_sets).double(), count)
    set_probs = torch.softmax(scores, dim=1).numpy()  # (maps, 38), each row adds up to 1
    true = (d["labels"][:, None, :] == valid_sets[None]).all(-1)
    assert true.any(1).all(), "some maps have a combination the validation split doesn't have"
    return set_probs, true.argmax(1), d["probs"], d["labels"]


def cutoff(scores, alpha):
    """The conformal cut-off: the k-th smallest of the n calibration scores, with k = ceil((n + 1)(1 - alpha)).
    With too few calibration maps for this alpha (k > n), nothing can be ruled out, so the cut-off is infinite."""
    k = int(np.ceil((len(scores) + 1) * (1 - alpha)))
    return np.sort(scores)[k - 1] if k <= len(scores) else np.inf


def main():
    p = argparse.ArgumentParser(description="Candidate sets of label combinations with a coverage guarantee")
    p.add_argument("--cal", required=True, help="Validation probabilities (.npz from evaluate.py --split val)")
    p.add_argument("--test", required=True, help="Test probabilities (.npz from evaluate.py), same model and same --tta")
    args = p.parse_args()

    valid_sets = np.unique(np.load(args.cal)["labels"], axis=0)  # the 38 real combinations
    cal_p, cal_true, cal_probs, cal_labels = load(args.cal, valid_sets)
    test_p, test_true, test_probs, test_labels = load(args.test, valid_sets)
    rows = np.arange(len(test_p))
    print(f"{len(valid_sets)} combinations | calibrated on {len(cal_p)} validation maps | tested on {len(test_p)} maps")
    print(f"              |  ours ({len(valid_sets)} combinations)                 |  per label (8 yes/no questions)")
    print(" alpha target | covered  worst class  set size  one answer |  covered  set size  has impossible")

    for alpha in [0.05, 0.02, 0.01, 0.005]:
        # ours: keep every combination whose probability is at least 1 - q
        q = cutoff(1 - cal_p[np.arange(len(cal_p)), cal_true], alpha)
        sets = test_p >= 1 - q
        sets[rows, test_p.argmax(1)] = True  # the top answer is always kept, so no set is empty
        covered = sets[rows, test_true]
        worst = min(covered[test_true == c].mean() for c in np.unique(test_true))  # lowest coverage of any combination

        # per label: each defect keeps "yes" and/or "no"; one cut-off for all 8 (through the max), so all 8 are covered
        p_true = np.where(cal_labels == 1, cal_probs, 1 - cal_probs)
        q8 = cutoff((1 - p_true).max(1), alpha)
        yes = (1 - test_probs <= q8) | (test_probs >= 0.5)  # "present" still possible (the 0.5 answer is always kept)
        no = (test_probs <= q8) | (test_probs < 0.5)  # "absent" still possible
        covered8 = np.where(test_labels == 1, yes, no).all(1)
        size8 = (yes.astype(int) + no).prod(1)  # number of combinations in the set
        real8 = np.where(valid_sets[None] == 1, yes[:, None], no[:, None]).all(-1).sum(1)  # how many of them are real

        print(f" {alpha:5.3f} {100 * (1 - alpha):5.1f}% | {100 * covered.mean():6.2f}%  {100 * worst:9.1f}%"
              f"  {sets.sum(1).mean():8.2f}  {100 * (sets.sum(1) == 1).mean():9.1f}% |"
              f"  {100 * covered8.mean():6.2f}%  {size8.mean():8.2f}  {100 * (size8 > real8).mean():13.1f}%")


if __name__ == "__main__":
    main()
