import torch
import torch.nn as nn


def lowrank_rank(kind, c_in, c_out, k, h_in, w_in, stride, mults_ratio, multiple=1):
    """
    Rank whose factorized form needs `mults_ratio` x the dense conv's multiplications; with multiple > 1 it is
    rounded to a multiple of that (hardware channel-group size) so no MAC lanes idle.
    """
    h_out, w_out = h_in // stride, w_in // stride
    dense = c_out * c_in * k * k * h_out * w_out
    if kind == "spatial":
        per_rank = k * h_out * (c_in * w_in + c_out * w_out)
        max_rank = k * min(c_in, c_out)
    elif kind == "filter":
        per_rank = (c_in * k * k + c_out) * h_out * w_out
        max_rank = min(c_out, c_in * k * k)
    else:
        raise ValueError(kind)
    r = max(1, min(max_rank, round(mults_ratio * dense / per_rank)))
    if multiple > 1:
        r = min(max_rank, max(multiple, multiple * round(r / multiple)))
    return r


SLOTS = ("stack1.conv1", "stack1.conv2", "stack2.conv1", "stack2.conv2", "stack3.conv1", "stack3.conv2")


def parse_layers(spec):
    """
    Per-slot decomposition, one token per SLOTS entry, dot-separated: d (dense), s<r> (spatial, rank r),
    f<r> (filter, rank r); e.g. "s8.s8.d.s24.s24.s48" -> {"stack1.conv1": ("spatial", 8), ...}
    """
    toks = spec.split(".")
    assert len(toks) == len(SLOTS), f"need {len(SLOTS)} tokens: {spec}"
    kinds = {"d": "dense", "s": "spatial", "f": "filter"}
    return {s: (kinds[t[0]], int(t[1:]) if t[1:] else None) for s, t in zip(SLOTS, toks)}


def conv3x3(c_in, c_out, stride, h_in, kind="dense", mults_ratio=1.0, rank_multiple=1, rank=None):
    """
    rank: explicit factorization rank (overrides mults_ratio)
    dense  : k x k conv
    spatial: C_in x k x 1 conv (r filters) -> BN -> r x 1 x k conv (C_out filters)
    filter : C_in x k x k conv (r filters) -> BN -> 1x1 conv (C_out filters)
    The inner BN has no nonlinearity after it, so it folds into the second conv and the
    deployed layer is exactly a rank-r factorization.
    """
    if kind == "dense":
        return nn.Conv2d(c_in, c_out, 3, stride, 1, bias=False)
    r = rank or lowrank_rank(kind, c_in, c_out, 3, h_in, h_in, stride, mults_ratio, rank_multiple)
    if kind == "spatial":
        return nn.Sequential(
            nn.Conv2d(c_in, r, (3, 1), (stride, 1), (1, 0), bias=False),
            nn.BatchNorm2d(r, eps=1e-3, momentum=0.01),
            nn.Conv2d(r, c_out, (1, 3), (1, stride), (0, 1), bias=False),
        )
    return nn.Sequential(
        nn.Conv2d(c_in, r, 3, stride, 1, bias=False),
        nn.BatchNorm2d(r, eps=1e-3, momentum=0.01),
        nn.Conv2d(r, c_out, 1, 1, 0, bias=False),
    )


class ResBlock(nn.Module):
    def __init__(self, c_in, c_out, stride, h_in=32, kind="dense", mults_ratio=1.0, rank_multiple=1, layers=None):
        super().__init__()
        k1, r1 = (layers or {}).get("conv1", (kind, None))
        k2, r2 = (layers or {}).get("conv2", (kind, None))
        self.conv1 = conv3x3(c_in, c_out, stride, h_in, k1, mults_ratio, rank_multiple, r1)
        self.bn1 = nn.BatchNorm2d(c_out, eps=1e-3, momentum=0.01)
        self.conv2 = conv3x3(c_out, c_out, 1, h_in // stride, k2, mults_ratio, rank_multiple, r2)
        self.bn2 = nn.BatchNorm2d(c_out, eps=1e-3, momentum=0.01)
        self.relu = nn.ReLU(inplace=True)
        # MLPerf Tiny reference: identity in the first stack, bare 1x1 conv (no BN) when shape changes
        self.shortcut = None
        if stride != 1 or c_in != c_out:
            self.shortcut = nn.Conv2d(c_in, c_out, 1, stride, 0, bias=True)

    def forward(self, x):
        y = self.relu(self.bn1(self.conv1(x)))
        y = self.bn2(self.conv2(y))
        s = x if self.shortcut is None else self.shortcut(x)
        return self.relu(s + y)


class ResNet8(nn.Module):
    """
    MLPerf Tiny image classification model (mlcommons/tiny, resnet_v1_eembc).
    filters=16 is the original ~78k-param version, filters=26 is the current reference default.
    Keras BN defaults (eps=1e-3, momentum=0.99) are mirrored.

    kind/mults_ratio factorize the six 3x3 convs inside the residual stacks (conv0, the 1x1
    shortcuts and fc stay dense) so each needs `mults_ratio` x its dense multiplications; rank_multiple
    rounds those ranks to the hardware channel-group size. layers (parse_layers) sets kind and rank per slot
    instead, for the per-layer selector.
    """

    def __init__(self, filters=16, num_classes=10, kind="dense", mults_ratio=1.0, rank_multiple=1, layers=None):
        super().__init__()
        f = filters
        if isinstance(layers, str):
            layers = parse_layers(layers)
        per = {i: {s.split(".")[1]: v for s, v in (layers or {}).items() if s.startswith(f"stack{i}.")} for i in (1, 2, 3)}
        self.conv0 = nn.Conv2d(3, f, 3, 1, 1, bias=False)
        self.bn0 = nn.BatchNorm2d(f, eps=1e-3, momentum=0.01)
        self.relu = nn.ReLU(inplace=True)
        self.stack1 = ResBlock(f, f, 1, 32, kind, mults_ratio, rank_multiple, per[1] or None)
        self.stack2 = ResBlock(f, 2 * f, 2, 32, kind, mults_ratio, rank_multiple, per[2] or None)
        self.stack3 = ResBlock(2 * f, 4 * f, 2, 16, kind, mults_ratio, rank_multiple, per[3] or None)
        self.pool = nn.AvgPool2d(8)
        self.fc = nn.Linear(4 * f, num_classes)

        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                nn.init.kaiming_normal_(m.weight, mode="fan_in", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        x = self.relu(self.bn0(self.conv0(x)))
        x = self.stack3(self.stack2(self.stack1(x)))
        return self.fc(self.pool(x).flatten(1))


@torch.no_grad()
def init_from_dense(model, dense):
    """
    Start a (partly) factorized ResNet8 from a trained dense one of the same width: shared tensors are copied, each
    factorized slot gets the rank-r SVD of the dense kernel W[o, i, y, x]
      spatial (Tai et al. 2016): M[(i,y), (o,x)] = U S V^T -> 3x1 conv sqrt(S) U^T, 1x3 conv V sqrt(S)
      filter                   : M[o, (i,y,x)]   = U S V^T -> 3x3 conv sqrt(S) V^T, 1x1 conv U sqrt(S)
    The inner BN is set by calibrate_inner_bn so that it passes its input through unchanged.
    """
    dst = model.state_dict()
    for k, v in dense.state_dict().items():
        if k in dst and dst[k].shape == v.shape:
            dst[k].copy_(v)
    for slot in SLOTS:
        m = model.get_submodule(slot)
        if isinstance(m, nn.Conv2d):
            continue
        w = dense.get_submodule(slot).weight.detach().double()
        o, i = w.shape[:2]
        first, last = m[0], m[2]
        r = first.out_channels
        if first.kernel_size == (3, 1):
            u, s, vh = torch.linalg.svd(w.permute(1, 2, 0, 3).reshape(i * 3, o * 3), full_matrices=False)
            s = s[:r].sqrt()
            first.weight.copy_((u[:, :r] * s).T.reshape(r, i, 3, 1))
            last.weight.copy_((s[:, None] * vh[:r]).reshape(r, o, 3).permute(1, 0, 2).reshape(o, r, 1, 3))
        else:
            u, s, vh = torch.linalg.svd(w.reshape(o, i * 9), full_matrices=False)
            s = s[:r].sqrt()
            first.weight.copy_((s[:, None] * vh[:r]).reshape(r, i, 3, 3))
            last.weight.copy_((u[:, :r] * s).reshape(o, r, 1, 1))


@torch.no_grad()
def calibrate_inner_bn(model, x, bs=500):
    """Set every inner BN of a factorized slot to identity on data x (uint8 NCHW): gamma = std, beta = mean."""
    bns = {slot: model.get_submodule(slot)[1] for slot in SLOTS if not isinstance(model.get_submodule(slot), nn.Conv2d)}
    acc = {s: [0.0, 0.0, 0] for s in bns}
    hooks = [model.get_submodule(s)[0].register_forward_hook(
        lambda mod, inp, out, s=s: acc[s].__setitem__(slice(0, 3), [
            acc[s][0] + out.double().sum((0, 2, 3)), acc[s][1] + (out.double() ** 2).sum((0, 2, 3)),
            acc[s][2] + out.numel() // out.shape[1]])) for s in bns]
    was = model.training
    model.eval()
    for j in range(0, len(x), bs):
        model(x[j:j + bs].float())
    for h in hooks:
        h.remove()
    for s, bn in bns.items():
        mean = acc[s][0] / acc[s][2]
        var = (acc[s][1] / acc[s][2] - mean ** 2).clamp_min(0)
        bn.running_mean.copy_(mean)
        bn.running_var.copy_(var)
        bn.weight.copy_((var + bn.eps).sqrt())
        bn.bias.copy_(mean)
    model.train(was)
