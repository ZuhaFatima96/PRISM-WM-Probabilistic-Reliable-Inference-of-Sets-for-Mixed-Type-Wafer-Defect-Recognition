"""Wafer maps (MixedWM38, or WM-811K after prepare_wm811k.py): loading them, the fixed train/val/test split,
and the 8 ways to turn a wafer."""
import numpy as np
import torch
from sklearn.model_selection import train_test_split

DEFECTS = ["Center", "Donut", "Edge-Loc", "Edge-Ring", "Loc", "Near-full", "Scratch", "Random"]  # the 8 labels, in order
SPLIT_SEED = 3529  # fixed, so every run sees the same maps (and the same split as our RDP-Net runs)


def split_indices(labels):
    """Which maps go to train, val and test: 20% test first, then 10% of the rest for validation (about 72/8/20).
    The split is stratified, so every label combination has the same share in each split."""
    _, combination = np.unique(labels, axis=0, return_inverse=True)  # which of the 38 combinations each map has
    train, test = train_test_split(np.arange(len(labels)), test_size=0.2, stratify=combination,
                                   random_state=SPLIT_SEED)
    train, val = train_test_split(train, test_size=0.1, stratify=combination[train], random_state=SPLIT_SEED)
    return train, val, test


def get_split(data):
    """Train, val and test indices of a loaded .npz file. WM-811K files bring their own split (made by lot in
    prepare_wm811k.py); for MixedWM38 we make it with split_indices."""
    if "split" in data.files:
        return tuple(np.flatnonzero(data["split"] == k) for k in range(3))
    return split_indices(data["arr_1"])


def load_splits(path):
    """The maps (N, 1, 52, 52) and labels (N, 8) of each split, as a dict: {"train": (maps, labels), ...}."""
    data = np.load(path)
    maps = torch.from_numpy(data["arr_0"].astype(np.float32)).unsqueeze(1)  # 0 = no die, 1 = pass, 2 = fail
    labels = torch.from_numpy(data["arr_1"].astype(np.float32))  # 1 where the map has that defect type
    train, val, test = get_split(data)
    print(f"train {len(train)} | val {len(val)} | test {len(test)} maps")
    return {"train": (maps[train], labels[train]), "val": (maps[val], labels[val]), "test": (maps[test], labels[test])}


def batches(maps, labels, batch_size=128, shuffle=False):
    """Cuts the maps into batches, in a new random order every time if shuffle."""
    order = torch.randperm(len(maps), device=maps.device) if shuffle else torch.arange(len(maps), device=maps.device)
    for idx in order.split(batch_size):
        yield maps[idx], labels[idx]


def turn(x, t):
    """One of the 8 rotated or flipped versions of a batch of wafer maps (t = 0..7; t = 0 changes nothing).
    A defect keeps its label when the wafer is turned, so all 8 versions have the same labels."""
    x = torch.rot90(x, k=t % 4, dims=(-2, -1))
    return torch.flip(x, dims=(-1,)) if t >= 4 else x


def combination(name):
    """The label vector of a combination written as defect names joined by +, e.g. "Center+Loc+Scratch"."""
    parts = name.split("+")
    assert all(part in DEFECTS for part in parts), f"unknown defect type in {name}"
    return torch.tensor([float(d in parts) for d in DEFECTS])


def hold_out(splits, names):
    """Removes the maps of these combinations from the training and validation maps; the test maps keep them.
    The model then never sees these combinations, which tests what happens when a new combination turns up."""
    held = torch.stack([combination(n) for n in names])
    for part in ["train", "val"]:
        maps, labels = splits[part]
        seen = ~(labels[:, None, :] == held[None].to(labels.device)).all(-1).any(1)
        splits[part] = (maps[seen], labels[seen])
    print(f"held out {len(names)} combinations: train {len(splits['train'][0])} | val {len(splits['val'][0])} maps")
    return splits
