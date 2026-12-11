#!/usr/bin/env python3
"""Tests a trained model. Prints the accuracy (exact match) averaged over the 38 label combinations, precision,
recall and F1 (also averaged over the 38), how many outputs are impossible combinations, and accuracy by group.

python evaluate.py --data Wafer_Map_Datasets.npz --ckpt runs/x/best.pt --radius --decode --tta
python evaluate.py --data Wafer_Map_Datasets.npz --ckpt runs/softmax/best.pt --head softmax --tta --save-probs p.npz
"""
import argparse

import numpy as np
import torch
from sklearn.metrics import precision_recall_fscore_support

from data import hold_out, load_splits, turn
from model import add_model_args, build_model


def predict(model, maps, tta=False, batch_size=512, head="sigmoid"):
    """Defect probabilities (maps, 8) and count probabilities (maps, 5), or (maps, 0) without the count head.
    With the softmax head: the probability of each real combination (maps, combinations), and no counts.
    With tta, everything is averaged over the 8 rotated and flipped versions of each map."""
    model.eval()
    probs, counts = [], []
    with torch.no_grad():
        for x in maps.split(batch_size):
            out = torch.stack([model(turn(x, t)) for t in (range(8) if tta else [0])])  # (views, batch, outputs)
            if head == "softmax":
                probs.append(torch.softmax(out, dim=-1).mean(0))
                counts.append(out.new_zeros(len(x), 0))
            else:
                probs.append(torch.sigmoid(out[..., :8]).mean(0))
                counts.append(torch.softmax(out[..., 8:], dim=-1).mean(0))
    return torch.cat(probs), torch.cat(counts)


def combination_scores(probs, valid_sets, count_probs=None):
    """Log-probability (up to a constant) of each real combination, for every map: (maps, 38).
    A softmax over these scores gives the probability of each combination."""
    p = probs.clamp(1e-6, 1 - 1e-6)
    # sum of log p for the defects the combination has, and log(1 - p) for the ones it doesn't
    scores = torch.log(p) @ valid_sets.T + torch.log(1 - p) @ (1 - valid_sets).T
    if count_probs is not None and count_probs.shape[1] > 0:
        # with the count head: also add log P(this many defects)
        scores = scores + torch.log(count_probs.clamp_min(1e-6))[:, valid_sets.sum(1).long()]
    return scores


def decode(probs, valid_sets, count_probs=None):
    """My decoding: instead of switching each label on at 0.5, pick the most likely of the real combinations."""
    return valid_sets[combination_scores(probs, valid_sets, count_probs).argmax(1)]


def metrics(pred, labels, valid_sets):
    """Scores predicted label sets against the true ones, with each of the 38 combinations as one class."""
    def which(y):  # index of each map's combination in valid_sets, or -1 if it isn't a real one (impossible)
        match = (y[:, None, :] == valid_sets[None]).all(-1)
        return torch.where(match.any(1), match.float().argmax(1), -1).cpu().numpy()

    true, guess = which(labels), which(pred)
    classes = np.arange(len(valid_sets))
    per_class = np.array([np.mean(guess[true == c] == c) for c in classes])  # exact-match accuracy per combination
    precision, recall, f1, _ = precision_recall_fscore_support(true, guess, labels=classes, zero_division=0)
    sizes = valid_sets.sum(1).cpu().numpy()  # number of defects in each combination
    groups = {name: per_class[sizes == k].mean() for k, name in enumerate(["normal", "single", "2-mix", "3-mix", "4-mix"])
              if (sizes == k).any()}  # WM-811K has only normal and single
    return {"acc": per_class.mean(), "precision": precision.mean(), "recall": recall.mean(), "f1": f1.mean(),
            "impossible": int((guess == -1).sum()), "groups": groups}


def main():
    p = argparse.ArgumentParser(description="Test a trained model on MixedWM38")
    p.add_argument("--data", default="Wafer_Map_Datasets.npz", help="Path to the dataset .npz")
    p.add_argument("--ckpt", required=True, help="best.pt from train.py")
    add_model_args(p)
    p.add_argument("--decode", action="store_true", help="My decoding: pick only real combinations")
    p.add_argument("--tta", action="store_true", help="Average over the 8 rotated and flipped maps")
    p.add_argument("--split", default="test", choices=["test", "val"], help="val is only for the candidate sets")
    p.add_argument("--save-probs", help="Save the probabilities and the true labels to this .npz file")
    p.add_argument("--holdout", help="The combinations the model was trained without (as in train.py)")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    splits = load_splits(args.data)
    if args.holdout:
        splits = hold_out(splits, args.holdout.split(","))
    valid_sets = torch.unique(splits["train"][1], dim=0).to(device)  # the 38 real combinations, from training maps
    maps, labels = (t.to(device) for t in splits[args.split])
    model = build_model(args, len(valid_sets)).to(device)
    model.load_state_dict(torch.load(args.ckpt, map_location=device))

    probs, counts = predict(model, maps, tta=args.tta, head=args.head)
    if args.head == "softmax":
        pred = valid_sets[probs.argmax(1)]  # already one probability per real combination
    elif args.decode:
        print(f"Decoding over {len(valid_sets)} valid label sets")
        pred = decode(probs, valid_sets, counts)
    else:
        pred = (probs >= 0.5).float()  # the usual rule: a defect is there if its probability is at least 0.5
    m = metrics(pred, labels, valid_sets)
    if args.save_probs:
        np.savez(args.save_probs, probs=probs.cpu().numpy(), labels=labels.cpu().numpy(),
                 count_probs=counts.cpu().numpy(), valid_sets=valid_sets.cpu().numpy(), head=args.head)

    print(f"{args.split.capitalize()} acc (mean over the {len(valid_sets)} combinations): {m['acc']:.6f}")
    print(f"Precision mean: {100 * m['precision']:.3f}")
    print(f"Recall mean:    {100 * m['recall']:.3f}")
    print(f"F1 mean:        {100 * m['f1']:.3f}")
    print(f"Impossible label sets predicted: {m['impossible']} of {len(labels)} maps")
    for name, acc in m["groups"].items():
        print(f"  {name:6s} accuracy: {100 * acc:.2f}")


if __name__ == "__main__":
    main()
