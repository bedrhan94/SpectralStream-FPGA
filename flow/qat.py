"""
Quantization-aware fine-tuning that matches flow/quant.py's integer arithmetic.

A trained run is BN-folded (flow.quant.fold_resnet8) and the folded network is fine-tuned with
  - weights fake-quantized per output channel with max scaling, the way the integer model derives them
    (FC per tensor)
  - activations fake-quantized at the integer model's quantization points with learned step sizes
    (LSQ, Esser et al. 2020), initialized from the MSE calibration
  - every weight parametrized relative to its initial per-channel magnitude (see QLayerP)
  - conv2 and shortcut outputs rounded to the block-output grid before the residual add (int16 in hardware)
The fine-tuned layers and learned scales then go through flow.quant.quantize and the integer model is
evaluated on val; that is the reported number (final epoch, no checkpoint selection).

  python -m flow.qat --run runs/resnet8_f16_s0 --config w4a4 [--keep8 conv0,fc] --epochs 30
  python -m flow.qat --run ... --config w6a6 --wbits stack3.conv2=4,... --abits stack2=4,... --tag mp0.6
      (per-layer weight / per-tensor activation overrides, e.g. from flow.mixed)
  python -m flow.qat --run ... --config w4a4 --export_only --export runs/quant/<name>
      (no training: integer model + test vectors of the saved run, checked against its reported accuracy)
Outputs in runs/qat/<run>_<config>[_keep8][_<tag>]/ (result.json, qat.pt); --export also writes the integer model +
test vectors for the RTL.
"""
import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from flow.data import augment, load_cifar10
from flow.quant import (N_CAL, FLayer, accuracy, export, float_forward, fold_resnet8, int_forward, load_run,
                        parse_config, qrange, quantize)

ROOT = Path(__file__).resolve().parent.parent


def round_ste(x):
    return (x.round() - x).detach() + x


def fq_weight(w, bits, per_channel=True):
    qmax = (1 << (bits - 1)) - 1
    amax = w.detach().abs().flatten(1).amax(1) if per_channel else w.detach().abs().max().expand(w.shape[0])
    s = torch.where(amax > 1e-12, amax / qmax, torch.ones_like(amax)).view(-1, *([1] * (w.dim() - 1)))
    return round_ste(torch.clamp(w / s, -qmax, qmax)) * s


class ActQ(nn.Module):
    """LSQ-style fake quantizer: clamp(round(x / s), lo, hi) * s, step s = s0 * exp(theta) learned in log space."""

    def __init__(self, bits, signed, scale):
        super().__init__()
        self.lo, self.hi = qrange(bits, signed)
        self.s0 = float(scale)
        self.theta = nn.Parameter(torch.zeros(()))

    def step(self):
        return self.s0 * torch.exp(self.theta)

    def forward(self, x):
        s = self.step()
        return round_ste(torch.clamp(x / s, self.lo, self.hi)) * s


class QLayerP(nn.Module):
    """
    Weights and bias of one folded layer, parametrized relative to their initial magnitude: w = v * g with
    g the initial per-channel max |w| (per tensor for FC), b = u * b0. Folded layers differ by orders of
    magnitude (conv0 sees raw 0..255 pixels), and Adam moves every parameter by about lr per step, so
    without this one learning rate is a 300x different relative step across layers.
    """

    def __init__(self, fl, per_channel=True):
        super().__init__()
        w, b = fl.w.float(), fl.b.float()
        g = w.abs().flatten(1).amax(1) if per_channel else w.abs().max().expand(w.shape[0])
        g = torch.where(g > 1e-12, g, torch.ones_like(g)).view(-1, *([1] * (w.dim() - 1)))
        b0 = b.abs().max()
        self.register_buffer("g", g.clone())
        self.register_buffer("b0", b0 if b0 > 1e-12 else torch.ones(()))
        self.v = nn.Parameter(w / self.g)
        self.u = nn.Parameter(b / self.b0)
        self.per_channel = per_channel
        self.stride, self.pad = tuple(fl.stride), tuple(fl.pad)

    def weight(self, bits=None):
        return (self.v if bits is None else fq_weight(self.v, bits, self.per_channel)) * self.g

    def bias(self):
        return self.u * self.b0


def key(name):
    return name.replace(".", "__")


class QATNet(nn.Module):
    def __init__(self, slots, scales, wb, ab):
        super().__init__()
        self.wb = wb
        self.slot_layers = {s: [fl.name for fl in layers] for s, layers in slots.items() if s != "fc"}
        self.layers = nn.ModuleDict({key(fl.name): QLayerP(fl, per_channel=s != "fc")
                                     for s, group in slots.items() for fl in group})
        self.act_names = list(scales)
        self.acts = nn.ModuleDict({key(n): ActQ(ab(n), n.endswith(".t"), scales[n]) for n in scales})

    def conv(self, name, h):
        L = self.layers[key(name)]
        return F.conv2d(h, L.weight(self.wb(name)), L.bias(), L.stride, L.pad)

    def slot(self, name, h):
        layers = self.slot_layers[name]
        if len(layers) == 2:
            return self.conv(layers[1], self.acts[key(f"{name}.t")](self.conv(layers[0], h)))
        return self.conv(layers[0], h)

    def forward(self, x):
        a = self.acts["conv0"](F.relu(self.slot("conv0", x.float())))
        for i in (1, 2, 3):
            p = f"stack{i}"
            h = self.acts[key(f"{p}.conv1")](F.relu(self.slot(f"{p}.conv1", a)))
            y = self.slot(f"{p}.conv2", h)
            s = self.slot(f"{p}.shortcut", a) if f"{p}.shortcut" in self.slot_layers else a
            q = self.acts[key(p)]
            sb = q.step()
            a = q(F.relu(round_ste(y / sb) * sb + round_ste(s / sb) * sb))
        fc = self.layers["fc"]
        return F.linear(a.mean((2, 3)), fc.weight(self.wb("fc")), fc.bias())

    def to_slots(self, like):
        def fl(f):
            L = self.layers[key(f.name)]
            return FLayer(f.name, L.weight().detach().double().cpu(), L.bias().detach().double().cpu(), f.stride, f.pad)
        return {s: [fl(f) for f in group] for s, group in like.items()}

    def scales(self):
        return {n: self.acts[key(n)].step().item() for n in self.act_names}


def export_saved(slots, out_dir, x_cal, x_val, y_val, args):
    """Integer model + test vectors of a finished QAT run (its qat.pt), checked against the accuracy it reported."""
    ck = torch.load(out_dir / "qat.pt", map_location="cpu")
    result = json.loads((out_dir / "result.json").read_text())
    wbd, abd = ck["w_bits"], ck["a_bits"]
    net = QATNet(slots, ck["scales"], wbd.__getitem__, abd.__getitem__)
    net.load_state_dict(ck["state_dict"])  # the activation steps come from ck["scales"], not from the net
    q = quantize(net.to_slots(slots), x_cal, wbd, abd, act_scales=ck["scales"])
    acc = accuracy(lambda xb: int_forward(q, xb), x_val, y_val)
    if acc != result["val_qat_int"]:
        raise SystemExit(f"{out_dir.name}: rebuilt integer model gives {acc}, the run reported {result['val_qat_int']}")
    export(q, x_val[:args.n_vectors], args.export, {"run": result["run"], "config": args.config, "qat": out_dir.name,
                                                    "split": "val", "val_acc_int": acc})
    print(f"exported {out_dir.name} -> {args.export} (val int {acc:.4f})", flush=True)


def main(args):
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = load_cifar10(device)
    x_tr, y_tr = data["train"]
    x_val, y_val = data["val"]
    x_cal = x_tr[:N_CAL]

    model, res = load_run(args.run, device)
    slots = fold_resnet8(model)
    w_bits, a_bits = parse_config(args.config)
    keep8 = [n for n in args.keep8.split(",") if n]
    layers = [fl.name for group in slots.values() for fl in group]
    _, acts = float_forward(slots, x_cal[:2])
    wbd = {n: 8 if n in keep8 else w_bits for n in layers}
    abd = dict.fromkeys(acts, a_bits)
    for spec, bits in ((args.wbits, wbd), (args.abits, abd)):
        for item in filter(None, spec.split(",")):
            n, b = item.split("=")
            if n not in bits:
                raise SystemExit(f"unknown layer/tensor {n!r}; known: {', '.join(bits)}")
            bits[n] = int(b)

    tag = f"{Path(args.run).name}_{args.config}" + ("_keep8" if keep8 else "") + (f"_{args.tag}" if args.tag else "")
    out_dir = ROOT / "runs" / "qat" / tag
    if args.export_only:
        return export_saved(slots, out_dir, x_cal, x_val, y_val, args)
    acc_float = accuracy(lambda xb: model(xb.float()), x_val, y_val)
    q_ptq = quantize(slots, x_cal, wbd, abd)
    acc_ptq = accuracy(lambda xb: int_forward(q_ptq, xb), x_val, y_val)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"{tag}: float={acc_float:.4f} ptq_int={acc_ptq:.4f}", flush=True)

    net = QATNet(slots, {n: q_ptq["scales"][n] for n in acts}, wbd.__getitem__, abd.__getitem__).to(device)
    net = net.to(memory_format=torch.channels_last)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr)
    steps_per_epoch = len(x_tr) // args.batch_size
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.epochs * steps_per_epoch,
                                                pct_start=0.05, anneal_strategy="cos")
    history, t0 = [], time.time()
    for epoch in range(1, args.epochs + 1):
        net.train()
        perm = torch.randperm(len(x_tr), device=device)
        loss_sum = torch.zeros((), device=device)
        for step in range(steps_per_epoch):
            idx = perm[step * args.batch_size:(step + 1) * args.batch_size]
            xb = augment(x_tr[idx].float()).contiguous(memory_format=torch.channels_last)
            loss = F.cross_entropy(net(xb), y_tr[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            loss_sum += loss.detach()
        row = {"epoch": epoch, "train_loss": (loss_sum / steps_per_epoch).item(), "elapsed_sec": time.time() - t0}
        if epoch % args.eval_every == 0 or epoch == args.epochs:
            net.eval()
            row["val_acc_fakequant"] = accuracy(net, x_val, y_val)
        history.append(row)
        print(json.dumps(row), flush=True)

    net.eval()
    new_slots = net.to_slots(slots)
    q = quantize(new_slots, x_cal, wbd, abd, act_scales=net.scales())
    acc_int = accuracy(lambda xb: int_forward(q, xb), x_val, y_val)
    result = {"run": Path(args.run).name, "config": args.config, "keep8": keep8, "tag": args.tag,
              "w_bits": wbd, "a_bits": abd, "split": "val",
              "epochs": args.epochs, "lr": args.lr, "batch_size": args.batch_size, "seed": args.seed,
              "val_float": acc_float, "val_ptq_int": acc_ptq, "val_qat_int": acc_int,
              "val_qat_fakequant": history[-1].get("val_acc_fakequant"),
              "max_acc_bits": max(L.acc_bits for L in q["layers"].values()), "history": history}
    (out_dir / "result.json").write_text(json.dumps(result, indent=2))
    torch.save({"state_dict": net.state_dict(), "scales": net.scales(), "w_bits": wbd, "a_bits": abd}, out_dir / "qat.pt")
    if args.export:
        export(q, x_val[:args.n_vectors], args.export, {"run": result["run"], "config": args.config, "qat": True,
                                                        "split": "val", "val_acc_int": acc_int})
    print(f"DONE {tag}: float={acc_float:.4f} ptq_int={acc_ptq:.4f} qat_int={acc_int:.4f} "
          f"(fake-quant {result['val_qat_fakequant']:.4f})", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--config", default="w4a4")
    p.add_argument("--keep8", default="", help="comma separated layers whose weights stay 8-bit, e.g. conv0,fc")
    p.add_argument("--wbits", default="", help="per-layer weight bits overriding --config, e.g. conv0=8,stack3.conv2=4")
    p.add_argument("--abits", default="", help="per-tensor activation bits overriding --config, e.g. stack2=4")
    p.add_argument("--tag", default="", help="suffix of the output directory")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--eval_every", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--export", default="")
    p.add_argument("--export_only", action="store_true", help="no training: export the run's saved qat.pt to --export")
    p.add_argument("--n_vectors", type=int, default=8)
    main(p.parse_args())
