"""
Hessian-aware bit sensitivity (HAWQ-style: Dong et al., HAWQ-V2 2020) for flow.mixed, as the stronger dense
mixed-precision baseline. On the BN-folded float network (the graph flow.quant quantizes), the Hessian trace of the
training loss is estimated with Hutchinson's method for every layer's weights and every quantized activation tensor;
the expected loss increase of quantizing it to b bits is

  weights      Omega_w(l, b) = Tr(H_Wl) / n_l * ||Q_b(W_l) - W_l||^2      (per-channel symmetric, max scaling)
  activations  Omega_a(t, b) = Tr(H_at) / n_t * sum ||Q_b(a_t) - a_t||^2  (per-tensor MSE-optimal clipping)

both from the second-order term (1/2 dropped), on the same batches, so weights and activations are comparable.
Train images only (no augmentation); val stays the selection split. Rows are written in flow.sensitivity's format
(drop_pt := 100 * Omega) so `flow.mixed --sens_kind hawq` allocates bits with the same greedy BOPs budget.

  python -m flow.hawq --runs runs/resnet8_f16_s0 [--batches 8 --batch_size 256 --samples 32]
Writes runs/analysis/hawq_<run>.json.
"""
import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from flow.data import load_cifar10
from flow.quant import fold_resnet8, load_run, mse_clip, qrange

ROOT = Path(__file__).resolve().parent.parent


def forward(slots, weights, x, acts):
    """float32 forward of the folded graph with the quantization points recorded in acts (differentiable)."""
    def keep(name, t):
        acts[name] = t
        return t

    def run(name, h):
        layers = slots[name]
        for i, L in enumerate(layers):
            w, b = weights[L.name]
            h = F.conv2d(h, w, b, L.stride, L.pad)
            if i < len(layers) - 1:
                h = keep(f"{name}.t", h)
        return h

    a = keep("conv0", F.relu(run("conv0", x)))
    for i in (1, 2, 3):
        p = f"stack{i}"
        h = keep(f"{p}.conv1", F.relu(run(f"{p}.conv1", a)))
        y = run(f"{p}.conv2", h)
        s = run(f"{p}.shortcut", a) if f"{p}.shortcut" in slots else a
        a = keep(p, F.relu(y + s))
    w, b = weights["fc"]
    return a.mean((2, 3)) @ w.T + b


def hutchinson(slots, weights, batches, samples):
    """("w", layer) / ("a", tensor) -> Hessian trace per element (layers and tensors share names, e.g. conv0)"""
    sums, counts = {}, {}
    for x, y in batches:
        acts = {}
        loss = F.cross_entropy(forward(slots, weights, x, acts), y)
        names = [("w", n) for n in weights] + [("a", n) for n in acts]
        tensors = [weights[n][0] for n in weights] + [acts[n] for n in acts]
        grads = torch.autograd.grad(loss, tensors, create_graph=True)
        # one block at a time (v is zero outside the block): probing all blocks with one vector adds the
        # zero-mean cross terms v_i' H_ij v_j, whose variance from the large activation blocks swamps small traces
        for n, t, g in zip(names, tensors, grads):
            for _ in range(samples):
                v = torch.randint_like(g, 2) * 2 - 1
                hv = torch.autograd.grad(g, t, grad_outputs=v, retain_graph=True)[0]
                sums[n] = sums.get(n, 0.0) + (v * hv).sum().item()
                counts[n] = counts.get(n, 0) + 1
        numel = {n: t.numel() for n, t in zip(names, tensors)}
    return {n: sums[n] / counts[n] / numel[n] for n in sums}


def weight_perturbation(w, bits, per_channel=True):
    qmax = (1 << (bits - 1)) - 1
    amax = w.abs().flatten(1).amax(1) if per_channel else w.abs().max().expand(w.shape[0])
    s = torch.where(amax > 0, amax / qmax, torch.ones_like(amax)).view(-1, *([1] * (w.dim() - 1)))
    return ((torch.clamp(torch.round(w / s), -qmax, qmax) * s - w) ** 2).sum().item()


def act_perturbation(a, bits, signed):
    lo, hi = qrange(bits, signed)
    s = mse_clip(a, bits, signed) / hi
    return ((torch.clamp(torch.round(a / s), lo, hi) * s - a) ** 2).sum().item()


def main(args):
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = load_cifar10(device)
    x_tr, y_tr = data["train"]
    bits = [int(b) for b in args.bits.split(",")]
    for run in args.runs:
        model, _ = load_run(run, device)
        slots = fold_resnet8(model)
        weights = {L.name: (L.w.float().to(device).requires_grad_(True), L.b.float().to(device))
                   for group in slots.values() for L in group}
        idx = torch.randperm(len(x_tr), device=device)[:args.batches * args.batch_size]
        batches = [(x_tr[idx[i:i + args.batch_size]].float(), y_tr[idx[i:i + args.batch_size]])
                   for i in range(0, len(idx), args.batch_size)]
        trace = hutchinson(slots, weights, batches, args.samples)

        rows = []
        with torch.no_grad():
            for n, (w, _) in weights.items():
                for b in bits:
                    om = trace[("w", n)] * weight_perturbation(w.detach(), b, per_channel=n != "fc")
                    rows.append({"kind": "w", "name": n, "bits": b, "omega": om, "drop_pt": 100 * om,
                                 "trace_per_elem": trace[("w", n)], "elements": w.numel()})
            pert = {}
            for x, _ in batches:
                acts = {}
                forward(slots, weights, x, acts)
                for t, a in acts.items():
                    for b in bits:
                        pert[(t, b)] = pert.get((t, b), 0.0) + act_perturbation(a.detach(), b, t.endswith(".t"))
            for (t, b), p in pert.items():
                om = trace[("a", t)] * p / len(batches)
                rows.append({"kind": "a", "name": t, "bits": b, "omega": om, "drop_pt": 100 * om,
                             "trace_per_elem": trace[("a", t)], "elements": acts[t][0].numel()})
        dest = ROOT / "runs" / "analysis" / f"hawq_{Path(run).name}.json"
        dest.write_text(json.dumps({"run": Path(run).name, "method": "hawq-v2 hutchinson", "split": "train",
                                    "batches": args.batches, "batch_size": args.batch_size, "samples": args.samples,
                                    "rows": rows}, indent=2))
        top = sorted((r for r in rows if r["bits"] == min(bits)), key=lambda r: -r["omega"])[:6]
        print(f"{Path(run).name}: most sensitive at {min(bits)} bits: "
              + ", ".join(f"{r['kind']}:{r['name']} {r['omega']:.2e}" for r in top), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--bits", default="6,4")
    p.add_argument("--batches", type=int, default=8)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--samples", type=int, default=32)
    p.add_argument("--seed", type=int, default=0)
    main(p.parse_args())
