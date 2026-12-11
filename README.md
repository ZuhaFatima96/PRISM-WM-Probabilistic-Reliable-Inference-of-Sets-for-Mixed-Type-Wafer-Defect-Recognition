# PRISM-WM: Conformal Prediction Sets and Error-Controlled Accept-or-Refer Decisions for Mixed-Type Wafer Defect Recognition

Code for the paper of the same name (submitted to IEEE Transactions on Semiconductor Manufacturing).
PRISM-WM turns a multi-label wafer map classifier's outputs into answers that are always real defect combinations,
candidate sets with guaranteed coverage, and an accept-or-refer rule with a guaranteed error rate among the wafers
it accepts.

The model is a standard ResNet-18 (from torchvision) plus a few parts, each behind its own switch, so experiments
can measure what each one adds.

| Part | Switch | What it does |
|---|---|---|
| Rotation and flip | `--augment` in training, `--tta` in testing | Trains on maps turned one of 8 ways; at test time, averages over all 8 |
| Radius channel | `--radius` | Gives the network each die's distance from the wafer centre as a second input |
| Set-level loss | `--set-loss 1` | Trains the model to rank the true combination first among the 38 real ones |
| Valid-set decoding | `--decode` | Picks only real combinations at prediction time |
| Candidate sets, accept or refer | `conformal.py` | Lists the few combinations that contain the true one with a chosen probability, such as 99%, and accepts a wafer's answer only when the error rate among accepted wafers stays below a target |
| Per-defect queries | `--defect-queries --last-stride 1` | Each defect type learns where to look on a 4x4 feature map |
| Count head | `--count-head` | Also predicts how many defects the map has; decoding uses it |

Switches used only for comparisons and checks:

| Switch | What it does |
|---|---|
| `--head softmax` | One output per real combination instead of one per defect type: a plain 38-class classifier |
| `--arch convnext_tiny` | A second, quite different network (torchvision's ConvNeXt-Tiny) instead of the ResNet-18 |
| `--holdout Edge-Loc+Loc,...` | Keeps these combinations out of training and validation (they stay in the test maps) |
| `--init best.pt --freeze-backbone` | Starts from a saved model and trains only its last layer (a linear probe) |
| `prepare_wm811k.py --resize max` | Shrinks WM-811K maps so that every failing die is kept, instead of taking the nearest die |

## Files

| File | What it does |
|---|---|
| `data.py` | Loads MixedWM38, makes the fixed train/val/test split (72/8/20, seed 3529), turns maps |
| `model.py` | The network |
| `train.py` | Trains one model and keeps the epoch with the best validation accuracy |
| `evaluate.py` | Tests a model: threshold or decoding, with or without the 8 turned maps |
| `conformal.py` | Candidate sets (split conformal prediction) and accept-or-refer decisions, calibrated on random halves of the test maps |
| `show_attention.py` | Draws where each defect query looked |
| `check_duplicates.py` | Looks for repeated maps and test maps that also appear in training |
| `prepare_wm811k.py` | Converts WM-811K (real fab maps, one defect type each) to the same format, split by lot |

## Running

```
pip install -r requirements.txt
python train.py --data Wafer_Map_Datasets.npz --out runs/final --augment
python evaluate.py --data Wafer_Map_Datasets.npz --ckpt runs/final/best.pt --decode --tta --save-probs runs/final/probs_tta.npz
python conformal.py --probs runs/final/probs_tta.npz
```

`conformal.py` splits the test maps at random into two halves, sets the cut-offs on one half and checks them on
the other, 200 times; the validation maps are not used, because they already chose the training epoch.

The dataset is MixedWM38: https://www.kaggle.com/datasets/co1d7era/mixedtype-wafer-defect-datasets

The second dataset is WM-811K (Wu, Jang and Chen, IEEE Transactions on Semiconductor Manufacturing 28(1), 2015),
the file `LSWMD.pkl` (on Kaggle as "WM-811K wafer map" by QINGYI). Convert it once, then use every script as above:

```
python prepare_wm811k.py --pkl LSWMD.pkl --out wm811k.npz
python train.py --data wm811k.npz --out runs/wm811k --augment
```

Fine-tuning a saved model on a few labelled maps, for example 500 WM-811K maps:

```
python train.py --data wm811k.npz --out runs/ft500 --augment --init runs/final/best.pt --train-limit 500 --lr 1e-4
```

## Credit

The backbone is ResNet-18 (He et al., CVPR 2016) as implemented in torchvision; the second network is ConvNeXt-Tiny
(Liu et al., CVPR 2022), also from torchvision. We compare against RDP-Net (Liu and Wang, ISA Transactions 167,
2025) by running its authors' released code separately; none of that code is in this repository.
