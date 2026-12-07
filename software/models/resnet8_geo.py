"""
ResNet-8 (MLPerf Tiny) with the input generalized: in_channels and a square input size (multiple of 4) instead of the
fixed 3 x 32 x 32 of flow.models.ResNet8. Everything else is the original: the residual blocks, conv3x3 (dense /
spatial / filter factorizations, hardware-aligned ranks), BN settings and initialization are imported from
flow.models unchanged, and the parameter names (state_dict keys) are identical, so the original folding /
quantization code can be pointed at it in later stages.

The only structural differences: conv0 takes `in_channels`, the stacks are built for img_size / img_size/2 /
img_size/4, and the global average pool covers the img_size/4 x img_size/4 final map (8 x 8 at 32, 16 x 16 at 64).
tests/run_tests.py checks that ResNet8Geo(16, 3, 32) reproduces flow.models.ResNet8 bit for bit on a frozen run.

Co-design campaign (10_Spectral_CoDesign): `stem` selects the conv0 structure. "dense" (default) is the frozen
C x 3x3 -> f convolution, constructed exactly as before. The factorized stems are two-layer slots in the format the
frozen folding / quantization code already handles (conv, inner BN without nonlinearity, conv):
  pw<r>    pointwise-first: 1x1 C -> r, BN, 3x3 r -> f  (a learned spectral projection, rank r along the bands)
  fsvd<r>  filter-SVD:      3x3 C -> r, BN, 1x1 r -> f
"""
import torch
import torch.nn as nn

from flow.models import SLOTS, ResBlock, parse_layers


class ResNet8Geo(nn.Module):
    def __init__(self, filters=16, in_channels=3, img_size=32, num_classes=10, kind="dense", mults_ratio=1.0,
                 rank_multiple=1, layers=None, stem="dense"):
        super().__init__()
        assert img_size % 4 == 0, img_size
        f, h = filters, img_size
        if isinstance(layers, str):
            layers = parse_layers(layers)
        per = {i: {s.split(".")[1]: v for s, v in (layers or {}).items() if s.startswith(f"stack{i}.")} for i in (1, 2, 3)}
        self.in_channels, self.img_size, self.stem = in_channels, img_size, stem
        self.conv0 = make_stem(stem, in_channels, f)
        self.bn0 = nn.BatchNorm2d(f, eps=1e-3, momentum=0.01)
        self.relu = nn.ReLU(inplace=True)
        self.stack1 = ResBlock(f, f, 1, h, kind, mults_ratio, rank_multiple, per[1] or None)
        self.stack2 = ResBlock(f, 2 * f, 2, h, kind, mults_ratio, rank_multiple, per[2] or None)
        self.stack3 = ResBlock(2 * f, 4 * f, 2, h // 2, kind, mults_ratio, rank_multiple, per[3] or None)
        self.pool = nn.AvgPool2d(h // 4)
        self.fc = nn.Linear(4 * f, num_classes)
        for m in self.modules():  # same initialization as flow.models.ResNet8
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                nn.init.kaiming_normal_(m.weight, mode="fan_in", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        x = self.relu(self.bn0(self.conv0(x)))
        x = self.stack3(self.stack2(self.stack1(x)))
        return self.fc(self.pool(x).flatten(1))


def make_stem(stem, c_in, f):
    if stem == "dense":
        return nn.Conv2d(c_in, f, 3, 1, 1, bias=False)
    for kind, k1, k2 in (("pw", 1, 3), ("fsvd", 3, 1)):
        if stem.startswith(kind) and stem[len(kind):].isdigit():
            r = int(stem[len(kind):])
            return nn.Sequential(nn.Conv2d(c_in, r, k1, 1, k1 // 2, bias=False),
                                 nn.BatchNorm2d(r, eps=1e-3, momentum=0.01),
                                 nn.Conv2d(r, f, k2, 1, k2 // 2, bias=False))
    raise ValueError(f"unknown stem {stem}")


@torch.no_grad()
def count_mults(model):
    """multiplications per image of every Conv2d / Linear at the model's input size (flow.analysis assumes 32x32)"""
    total, hooks = [0], []

    def hook(m, inp, out):
        if isinstance(m, nn.Conv2d):
            total[0] += out.shape[1] * out.shape[2] * out.shape[3] * m.in_channels // m.groups * m.kernel_size[0] * m.kernel_size[1]
        else:
            total[0] += m.in_features * m.out_features

    for m in model.modules():
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            hooks.append(m.register_forward_hook(hook))
    was = model.training
    model.eval()
    dev = next(model.parameters()).device
    model(torch.zeros(1, model.in_channels, model.img_size, model.img_size, device=dev))
    model.train(was)
    for h in hooks:
        h.remove()
    return total[0]


def slot_ranks(model):
    """layers spec of a built model (d / s<r> / f<r> per slot), e.g. to record the uniform arm's ranks"""
    out = []
    for s in SLOTS:
        m = model.get_submodule(s)
        if isinstance(m, nn.Conv2d):
            out.append("d")
        else:
            out.append(("s" if m[0].kernel_size == (3, 1) else "f") + str(m[0].out_channels))
    return ".".join(out)
