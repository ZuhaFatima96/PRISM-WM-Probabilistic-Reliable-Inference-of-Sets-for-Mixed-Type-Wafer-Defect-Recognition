"""The network: torchvision's ResNet-18, set up for 52x52 wafer maps, with each of my parts behind a switch."""
import torch
import torch.nn as nn
import torchvision


def add_radius(x):
    """Adds a second input channel: each die's distance from the wafer centre (0 in the middle, 1 at the edge)."""
    h, w = x.shape[-2:]
    rows = torch.arange(h, device=x.device, dtype=x.dtype) - (h - 1) / 2
    cols = torch.arange(w, device=x.device, dtype=x.dtype) - (w - 1) / 2
    radius = torch.sqrt(rows[:, None] ** 2 + cols[None, :] ** 2) / (min(h, w) / 2)
    return torch.cat([x, radius.expand(len(x), 1, h, w)], dim=1)


class WaferNet(nn.Module):
    """ResNet-18 with 8 outputs, one per defect type. The switches:
    radius: the radius channel; last_stride=1: the last feature map stays 4x4 instead of 2x2;
    defect_queries: each defect pools its own features; count_head: also predict how many defects there are."""

    def __init__(self, radius=False, last_stride=2, defect_queries=False, count_head=False, outputs=8):
        super().__init__()
        resnet = torchvision.models.resnet18(num_classes=outputs)  # random starting weights, not pretrained
        # a wafer map has 1 input channel (2 with the radius), not the 3 colours of a photo
        resnet.conv1 = nn.Conv2d(2 if radius else 1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        nn.init.kaiming_normal_(resnet.conv1.weight, mode="fan_out", nonlinearity="relu")  # same start as the rest
        if last_stride == 1:  # the last stage doesn't halve the map: 4x4 positions instead of 2x2, same weights
            resnet.layer4[0].conv1.stride = (1, 1)
            resnet.layer4[0].downsample[0].stride = (1, 1)
        self.radius = radius
        self.features = nn.Sequential(*list(resnet.children())[:-2])  # every layer before the average pooling
        self.fc = resnet.fc  # the last layer: 512 features -> 8 defect scores (or one score per combination)

        # per-defect queries: one learned vector per defect type, compared with the features at every position;
        # a softmax turns the matches into weights. They start at zero = equal weights = the usual average pooling
        self.queries = nn.Parameter(torch.zeros(8, 512)) if defect_queries else None
        # count head: how many defects the map has (0 to 4 in MixedWM38)
        self.count_fc = nn.Linear(512, 5) if count_head else None

    def forward(self, x):
        if self.radius:
            x = add_radius(x)
        f = self.features(x)  # (batch, 512, 2, 2), or (batch, 512, 4, 4) with last_stride=1
        pooled = f.mean(dim=(2, 3))  # (batch, 512): the average over all positions
        if self.queries is None:
            out = self.fc(pooled)
        else:
            h, w = f.shape[-2:]
            f = f.flatten(2)  # (batch, 512, positions)
            weights = torch.softmax(self.queries @ f / 512 ** 0.5, dim=-1)  # (batch, 8, positions): where each looks
            self.attention = weights.detach().unflatten(-1, (h, w))  # kept so show_attention.py can draw it
            per_defect = weights @ f.transpose(1, 2)  # (batch, 8, 512): one pooled feature vector per defect
            out = (per_defect * self.fc.weight).sum(-1) + self.fc.bias  # defect j is scored by row j of the last layer
        if self.count_fc is not None:
            out = torch.cat([out, self.count_fc(pooled)], dim=1)  # 8 defect scores, then 5 count scores
        return out


class ConvNeXtNet(nn.Module):
    """A second, quite different network: torchvision's ConvNeXt-Tiny (random starting weights) for 52x52 maps."""

    def __init__(self, outputs=8):
        super().__init__()
        self.net = torchvision.models.convnext_tiny(num_classes=outputs)
        self.net.features[0][0] = nn.Conv2d(1, 96, kernel_size=4, stride=4)  # 1 input channel, not 3 colours

    def forward(self, x):
        return self.net(x)


def add_model_args(parser):
    """The model switches. train.py, evaluate.py and show_attention.py take the same ones."""
    parser.add_argument("--radius", action="store_true", help="Add each die's distance from the centre as an input")
    parser.add_argument("--last-stride", type=int, default=2, help="1 keeps the last feature map at 4x4, not 2x2")
    parser.add_argument("--defect-queries", action="store_true", help="Each defect pools its own features")
    parser.add_argument("--count-head", action="store_true", help="Also predict how many defects the map has")
    parser.add_argument("--arch", default="resnet18", choices=["resnet18", "convnext_tiny"], help="Which network")
    parser.add_argument("--head", default="sigmoid", choices=["sigmoid", "softmax"],
                        help="sigmoid: one output per defect type (ours); softmax: one output per real combination")


def build_model(args, n_combinations=38):
    """The network the switches ask for. The softmax head needs the number of real combinations (38 in MixedWM38)."""
    outputs = n_combinations if args.head == "softmax" else 8
    if args.arch == "convnext_tiny":
        assert not (args.radius or args.defect_queries or args.count_head), "these switches are for the ResNet-18"
        return ConvNeXtNet(outputs)
    return WaferNet(radius=args.radius, last_stride=args.last_stride, defect_queries=args.defect_queries,
                    count_head=args.count_head, outputs=outputs)
