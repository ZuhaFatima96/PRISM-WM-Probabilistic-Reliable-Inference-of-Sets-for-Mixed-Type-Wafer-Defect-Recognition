#!/usr/bin/env python3
"""Check MixedWM38 (or WM-811K after prepare_wm811k.py) for repeated wafer maps, and for test maps that also appear
in training.

If test maps have copies (or near copies) in the training set, test accuracy is inflated.
Run on Kaggle with a GPU (step 3 compares every test map with every training map):
    !python check_duplicates.py --data {data_path}
"""
import argparse
from collections import defaultdict

import numpy as np
import torch

from data import get_split

p = argparse.ArgumentParser(description="Look for duplicate wafer maps in MixedWM38")
p.add_argument("--data", default="Wafer_Map_Datasets.npz", help="Path to the dataset .npz")
args = p.parse_args()

data = np.load(args.data)
maps, labels = data["arr_0"], data["arr_1"]
train_idx, _, test_idx = get_split(data)  # the same split as training


def turned_copies(m):
    """The 8 ways a wafer map can be rotated or flipped."""
    return [np.rot90(v, k) for v in (m, m.T) for k in range(4)]


# 1. Exact copies: the same map, as is, and also after rotating or flipping
exact_key = [m.tobytes() for m in maps]
turned_key = [min(v.tobytes() for v in turned_copies(m)) for m in maps]

for name, keys in [("as is", exact_key), ("after rotating or flipping", turned_key)]:
    groups = defaultdict(list)
    for i, k in enumerate(keys):
        groups[k].append(i)
    repeated = [g for g in groups.values() if len(g) > 1]
    conflicts = sum(len({labels[i].tobytes() for i in g}) > 1 for g in repeated)
    print(f"Copies {name}: {sum(len(g) for g in repeated)} of {len(maps)} maps are in a group of copies "
          f"({len(repeated)} groups; {conflicts} groups disagree on the labels)")

# 2. Leakage: test maps whose copy is in the training set
for name, keys in [("as is", exact_key), ("after rotating or flipping", turned_key)]:
    train_keys = {keys[i] for i in train_idx}
    leaked = sum(keys[i] in train_keys for i in test_idx)
    print(f"Test maps with a copy in training ({name}): {leaked} of {len(test_idx)} ({100 * leaked / len(test_idx):.2f}%)")

# 3. Near copies: for each test map, how many failed dies differ from its closest training map
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
fail = torch.from_numpy((maps >= 2).reshape(len(maps), -1)).float().to(device)  # 1 where a die failed
train_fail = fail[torch.from_numpy(train_idx).to(device)]
train_count = train_fail.sum(1)

closest = []
for chunk in torch.split(torch.from_numpy(test_idx).to(device), 512):
    test_fail = fail[chunk]
    # dies that differ = failed in one map but not the other = |a| + |b| - 2 * (a . b)
    differ = test_fail.sum(1, keepdim=True) + train_count[None, :] - 2 * test_fail @ train_fail.T
    closest.append(differ.min(1).values)
closest = torch.cat(closest).round().cpu().numpy()

print(f"Closest training map, failed dies that differ: median {np.median(closest):.0f}")
for limit in [0, 5, 20, 50]:
    share = 100 * np.mean(closest <= limit)
    print(f"  test maps within {limit:>2} dies of a training map: {share:.1f}%")
