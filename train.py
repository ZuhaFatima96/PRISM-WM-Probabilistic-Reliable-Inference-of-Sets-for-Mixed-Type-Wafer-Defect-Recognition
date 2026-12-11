#!/usr/bin/env python3
"""Trains one model and keeps the epoch with the best validation accuracy (best.pt) and the last epoch (last.pt).

python train.py --data Wafer_Map_Datasets.npz --out runs/x --radius --augment --set-loss 1 --seed 1
Fine-tuning a saved model on 500 random training maps of another dataset:
python train.py --data wm811k.npz --out runs/ft500 --augment --init runs/x/best.pt --train-limit 500 --lr 1e-4
A softmax classifier over the real combinations, and a model that never sees four combinations:
python train.py --data Wafer_Map_Datasets.npz --out runs/softmax --augment --head softmax
python train.py --data Wafer_Map_Datasets.npz --out runs/held --augment --holdout Edge-Loc+Loc,Center+Loc+Scratch
"""
import argparse
import csv
import os
import random

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from data import batches, hold_out, load_splits, turn
from evaluate import metrics, predict
from model import add_model_args, build_model


def accuracy(model, maps, labels, valid_sets, head="sigmoid"):
    """Exact-match accuracy averaged over the 38 combinations, with the usual 0.5 threshold
    (the softmax head picks its most likely combination)."""
    probs, _ = predict(model, maps, head=head)
    pred = valid_sets[probs.argmax(1)] if head == "softmax" else (probs >= 0.5).float()
    return metrics(pred, labels, valid_sets)["acc"]


def main():
    p = argparse.ArgumentParser(description="Train one model on MixedWM38")
    p.add_argument("--data", default="Wafer_Map_Datasets.npz", help="Path to the dataset .npz")
    p.add_argument("--out", required=True, help="Folder for log.csv and the checkpoints")
    p.add_argument("--seed", type=int, default=3529)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--augment", action="store_true", help="Train on maps rotated or flipped one of 8 ways")
    p.add_argument("--set-loss", type=float, default=0.0, help="Weight of my set-level loss (0 = off)")
    p.add_argument("--init", help="Start from this saved model instead of random weights (fine-tuning)")
    p.add_argument("--train-limit", type=int, help="Use only this many random training maps")
    p.add_argument("--holdout", help="Combinations to keep out of training and validation, e.g. Edge-Loc+Loc,Donut+Scratch")
    p.add_argument("--freeze-backbone", action="store_true", help="Train only the last layer (with --init)")
    add_model_args(p)
    args = p.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)  # also seeds the GPU
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cudnn.benchmark = True  # let cuDNN pick the fastest convolution algorithms

    # all maps go to the GPU once (about 0.4 GB), so batches don't have to be copied over at every step
    splits = {name: (x.to(device), y.to(device)) for name, (x, y) in load_splits(args.data).items()}
    if args.holdout:
        splits = hold_out(splits, args.holdout.split(","))
    train_maps, train_labels = splits["train"]
    valid_sets = torch.unique(train_labels, dim=0)  # the 38 real combinations, read from the training maps only
    if args.train_limit:  # keep a random subset of the training maps (the same subset for the same seed)
        keep = np.random.default_rng(args.seed).choice(len(train_maps), args.train_limit, replace=False)
        keep = torch.as_tensor(keep, device=device)
        train_maps, train_labels = train_maps[keep], train_labels[keep]
        print(f"training on {len(keep)} random training maps")

    assert args.head == "sigmoid" or not (args.set_loss or args.count_head), "the softmax head has no 8 defect scores"
    model = build_model(args, len(valid_sets)).to(device)
    if args.init:
        model.load_state_dict(torch.load(args.init, map_location=device))
    if args.freeze_backbone:  # a linear probe: only the last layer learns, the rest stays as it was
        assert args.arch == "resnet18", "--freeze-backbone is only set up for the ResNet-18"
        for name, param in model.named_parameters():
            param.requires_grad = name.startswith("fc.")
    optimizer = torch.optim.Adam([w for w in model.parameters() if w.requires_grad], lr=args.lr)
    os.makedirs(args.out, exist_ok=True)
    log_path = os.path.join(args.out, "log.csv")
    with open(log_path, "w", newline="") as f:
        csv.writer(f).writerow(["epoch", "loss", "val_acc", "test_acc"])

    best_acc, best_epoch = -1.0, -1  # below 0, so best.pt is saved at least once
    steps = (len(train_maps) + args.batch_size - 1) // args.batch_size
    for epoch in range(args.epochs):
        model.train()
        if args.freeze_backbone:
            model.features.eval()  # the frozen layers also keep their batch-norm statistics
        for x, y in tqdm(batches(train_maps, train_labels, args.batch_size, shuffle=True), total=steps,
                         desc=f"epoch {epoch + 1}/{args.epochs}", leave=False):
            if args.augment:
                x = turn(x, random.randint(0, 7))  # the whole batch is rotated or flipped one of 8 ways
            out = model(x)
            if args.head == "softmax":  # one score per real combination: cross-entropy with the true one
                target = (y[:, None, :] == valid_sets[None]).all(-1).float().argmax(1)
                loss = F.cross_entropy(out, target)
                logits = None
            else:
                logits = out[:, :8]  # the 8 defect scores (with the count head, its 5 scores come after them)
                loss = F.binary_cross_entropy_with_logits(logits, y)  # the usual multi-label loss (BCE)
            if args.set_loss > 0:
                # my set-level loss: score each real combination by adding the logits of the defects it contains,
                # then softmax over the 38 combinations and cross-entropy with the true one
                target = (y[:, None, :] == valid_sets[None]).all(-1).float().argmax(1)  # index of the true one
                loss = loss + args.set_loss * F.cross_entropy(logits @ valid_sets.T, target)
            if args.count_head:
                # the count head learns how many defects each map has: cross-entropy over the 5 answers (0 to 4)
                loss = loss + F.cross_entropy(out[:, 8:], y.sum(1).long())
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        # the epoch is chosen on validation; test accuracy is only logged, never used for choosing
        val_acc = accuracy(model, *splits["val"], valid_sets, args.head)
        test_acc = accuracy(model, *splits["test"], valid_sets, args.head)
        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow([epoch, loss.item(), val_acc, test_acc])
        torch.save(model.state_dict(), os.path.join(args.out, "last.pt"))
        if val_acc > best_acc:
            best_acc, best_epoch = val_acc, epoch
            torch.save(model.state_dict(), os.path.join(args.out, "best.pt"))
    print(f"Best val acc: {best_acc:.6f} @ epoch {best_epoch}")


if __name__ == "__main__":
    main()
