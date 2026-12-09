#!/usr/bin/env python3
"""Draws where each defect query looked, for a few test maps (models trained with --defect-queries).

Each row is one wafer: the map itself, then one panel per defect type with that defect's attention weights over the
last feature map, stretched over the wafer. Panel titles give the model's probability; true defects are in red.

python show_attention.py --data Wafer_Map_Datasets.npz --ckpt runs/x/best.pt --radius --last-stride 1
"""
import argparse

import matplotlib
matplotlib.use("Agg")  # draw to a file, no screen needed
import matplotlib.pyplot as plt
import torch

from data import DEFECTS, load_splits
from model import add_model_args, build_model


def main():
    p = argparse.ArgumentParser(description="Per-defect attention maps for a few test wafers")
    p.add_argument("--data", default="Wafer_Map_Datasets.npz", help="Path to the dataset .npz")
    p.add_argument("--ckpt", required=True, help="best.pt of a model trained with --defect-queries")
    add_model_args(p)
    p.add_argument("--maps", type=int, default=6, help="How many test maps to draw (ones with 2 or more defects)")
    p.add_argument("--out", default="attention_maps.png")
    args = p.parse_args()
    args.defect_queries = True  # the figure only exists for this kind of model

    model = build_model(args)
    model.load_state_dict(torch.load(args.ckpt, map_location="cpu"))
    model.eval()

    maps, labels = load_splits(args.data)["test"]
    keep = (labels.sum(1) >= 2).nonzero().flatten()[: args.maps]  # mixed-type maps are the interesting ones
    x, y = maps[keep], labels[keep]
    with torch.no_grad():
        probs = torch.sigmoid(model(x)[:, :8])
    attention = model.attention  # (maps, 8, h, w)

    fig, axes = plt.subplots(len(x), 9, figsize=(18, 2.2 * len(x)), squeeze=False)
    for i in range(len(x)):
        axes[i, 0].imshow(x[i, 0], cmap="gray_r", vmin=0, vmax=2)
        axes[i, 0].set_title("true: " + ", ".join(n for n, v in zip(DEFECTS, y[i]) if v), fontsize=8)
        for j in range(8):
            ax = axes[i, j + 1]
            ax.imshow(x[i, 0], cmap="gray_r", vmin=0, vmax=2)
            # stretch the small attention grid (e.g. 4x4) over the 52x52 wafer; one colour scale for every panel,
            # so a query that looks everywhere equally stays flat instead of being stretched into a pattern
            ax.imshow(attention[i, j], cmap="magma", alpha=0.6, extent=(-0.5, 51.5, 51.5, -0.5),
                      interpolation="bilinear", vmin=0, vmax=float(attention.max()))
            ax.set_title(f"{DEFECTS[j]} {probs[i, j]:.2f}", fontsize=8, color="red" if y[i, j] else "black")
    for ax in axes.flat:
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(args.out, dpi=120)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
