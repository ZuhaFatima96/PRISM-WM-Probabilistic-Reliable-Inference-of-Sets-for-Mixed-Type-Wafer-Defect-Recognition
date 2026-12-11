#!/usr/bin/env python3
"""Candidate sets with a guarantee, and accept-or-refer decisions, over the real label combinations.

The model gives every test map a probability for each real combination (38 in MixedWM38). The test maps are split
at random into two halves: one half (calibration) sets the cut-offs, the other half checks them. This is repeated
(200 times by default) and the averages are printed. The validation maps are not used, because they already chose
the training epoch.

1. Candidate sets (split conformal prediction): keep every combination whose probability is at least 1 - q, where
   q is set on the calibration half so that the true combination is in the set for at least 1 - alpha of the maps.
2. Accept or refer: accept the top combination when its probability is at least t, otherwise send the wafer to an
   engineer. t is the loosest threshold whose error rate among accepted maps is at most r with 95% confidence
   (selection with guaranteed risk, Geifman and El-Yaniv, 2017).

For comparison, sets are also made per label (8 separate yes/no questions with one shared cut-off), and the same
per-label sets with the impossible combinations taken out.

python evaluate.py --data Wafer_Map_Datasets.npz --ckpt runs/x/best.pt --decode --tta --save-probs runs/x/probs_tta.npz
python conformal.py --probs runs/x/probs_tta.npz
"""
import argparse

import numpy as np
import torch
from scipy.stats import beta

from evaluate import combination_scores


def load(path):
    """The probability of each real combination for every map, the index of the true one, and the raw outputs."""
    d = np.load(path)
    labels = d["labels"]
    valid_sets = d["valid_sets"] if "valid_sets" in d else np.unique(labels, axis=0)
    if "head" in d and str(d["head"]) == "softmax":
        set_probs = d["probs"]  # the softmax head already gives one probability per real combination
    else:
        count = torch.from_numpy(d["count_probs"]).double() if "count_probs" in d else None
        scores = combination_scores(torch.from_numpy(d["probs"]).double(), torch.from_numpy(valid_sets).double(), count)
        set_probs = torch.softmax(scores, dim=1).numpy()  # (maps, 38), each row adds up to 1
    match = (labels[:, None, :] == valid_sets[None]).all(-1)
    assert match.any(1).all(), "some test maps have a combination the model never saw in training"
    return set_probs, match.argmax(1), d["probs"], labels, valid_sets


def cutoff(scores, alpha):
    """The conformal cut-off: the k-th smallest of the n calibration scores, with k = ceil((n + 1)(1 - alpha)).
    With too few calibration maps for this alpha (k > n), nothing can be ruled out, so the cut-off is infinite."""
    k = int(np.ceil((len(scores) + 1) * (1 - alpha)))
    return np.sort(scores)[k - 1] if k <= len(scores) else np.inf


def choose_threshold(conf, wrong, r, delta=0.05):
    """Accept-or-refer threshold: the loosest one whose error rate among accepted maps is at most r, with
    confidence 1 - delta. A binary search over the calibration maps' confidences tests ceil(log2 n) thresholds; each
    test uses the exact (Clopper-Pearson) upper bound at confidence 1 - delta / steps, so all of them hold together.
    Returns infinity (accept nothing) if no tested threshold passes."""
    sorted_conf = np.sort(conf)
    steps = int(np.ceil(np.log2(len(conf))))
    low, high = 0, len(conf) - 1
    chosen = np.inf
    for _ in range(steps):
        z = int(np.ceil((low + high) / 2))
        accepted = conf >= sorted_conf[z]
        n, k = accepted.sum(), wrong[accepted].sum()
        bound = beta.ppf(1 - delta / steps, k + 1, n - k) if k < n else 1.0  # upper bound on the error rate
        if bound < r:
            chosen, high = sorted_conf[z], z  # passed: try a looser threshold
        else:
            low = z  # failed: try a stricter one
    return chosen


def per_label_sets(cal_probs, cal_labels, test_probs, alpha):
    """8 separate yes/no questions with one shared cut-off (through the max, so all 8 are covered together).
    Returns which answers are still possible for each defect: yes (present) and no (absent)."""
    p_true = np.where(cal_labels == 1, cal_probs, 1 - cal_probs)
    q8 = cutoff((1 - p_true).max(1), alpha)
    yes = (1 - test_probs <= q8) | (test_probs >= 0.5)  # the usual 0.5 answer is always kept
    no = (test_probs <= q8) | (test_probs < 0.5)
    return yes, no


def main():
    p = argparse.ArgumentParser(description="Candidate sets and accept-or-refer decisions, calibrated on test halves")
    p.add_argument("--probs", required=True, help="Test probabilities (.npz from evaluate.py --save-probs)")
    p.add_argument("--repeats", type=int, default=200, help="How many random halves")
    p.add_argument("--seed", type=int, default=2026)
    args = p.parse_args()

    set_probs, true, probs, labels, valid_sets = load(args.probs)
    top, conf = set_probs.argmax(1), set_probs.max(1)
    wrong = top != true
    sigmoid = probs.shape[1] == 8  # the per-label comparison needs the 8 defect probabilities
    print(f"{len(set_probs)} test maps, {len(valid_sets)} combinations | accuracy {100 * (1 - wrong.mean()):.2f}%"
          f" (plain, over all maps) | {args.repeats} random halves")

    rng = np.random.default_rng(args.seed)
    sets_rows, accept_rows = [], []
    for _ in range(args.repeats):
        order = rng.permutation(len(set_probs))
        cal, test = order[: len(order) // 2], order[len(order) // 2:]
        rows = np.arange(len(test))
        for alpha in [0.01, 0.005, 0.002]:
            q = cutoff(1 - set_probs[cal, true[cal]], alpha)
            sets = set_probs[test] >= 1 - q
            sets[rows, top[test]] = True  # the top answer is always kept, so no set is empty
            row = [alpha, sets[rows, true[test]].mean(), sets.sum(1).mean(), (sets.sum(1) == 1).mean()]
            if sigmoid:
                yes, no = per_label_sets(probs[cal], labels[cal], probs[test], alpha)
                covered8 = np.where(labels[test] == 1, yes, no).all(1)
                size8 = (yes.astype(int) + no).prod(1)  # how many combinations the per-label set holds
                real8 = np.where(valid_sets[None] == 1, yes[:, None], no[:, None]).all(-1).sum(1)  # how many are real
                row += [covered8.mean(), size8.mean(), real8.mean()]
            sets_rows.append(row)
        for r in [0.002, 0.005, 0.01]:
            t = choose_threshold(conf[cal], wrong[cal], r)
            accepted = conf[test] >= t
            accept_rows.append([r, accepted.mean(), wrong[test][accepted].mean() if accepted.any() else np.nan])

    print("\nCandidate sets         |  ours (combinations)              |  per label (8 yes/no questions)")
    print("  target  |  covered  set size  one answer |  covered  set size  real combinations only")
    sets_rows = np.array(sets_rows)
    for alpha in [0.01, 0.005, 0.002]:
        m = np.nanmean(sets_rows[sets_rows[:, 0] == alpha], axis=0)
        line = f"  {100 * (1 - alpha):5.1f}%  | {100 * m[1]:7.2f}%  {m[2]:8.2f}  {100 * m[3]:9.1f}% |"
        if sigmoid:
            line += f" {100 * m[4]:7.2f}%  {m[5]:8.2f}  {m[6]:10.2f}"
        print(line)

    print("\nAccept or refer (95% confidence)")
    print("  error at most |  accepted  error among accepted")
    accept_rows = np.array(accept_rows)
    for r in [0.002, 0.005, 0.01]:
        m = accept_rows[accept_rows[:, 0] == r]
        error = f"{100 * np.nanmean(m[:, 2]):9.2f}%" if np.isfinite(m[:, 2]).any() else "        -  (nothing accepted)"
        print(f"  {100 * r:12.1f}% | {100 * m[:, 1].mean():7.1f}%  {error}")


if __name__ == "__main__":
    main()
