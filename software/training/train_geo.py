"""
Float training of ResNet-8 on a satellite dataset: an isolated, adapted copy of flow/train.py (original unchanged).

Kept from flow/train.py: Adam lr 1e-3 with 0.99^epoch decay, coupled L2 1e-4 on conv kernels, batch 32, 500 epochs,
MLPerf Tiny augmentation (flow.data.augment: rotation ±15°, shift ±10 %, horizontal flip), raw uint8 inputs, BN eps
1e-3 / momentum 0.01, final-epoch weights (no checkpoint selection), --layers / --kind / --mults_ratio /
--rank_multiple / --init for the five arms' float models.
Changed: dataset and input shape (02_Software/dataloaders, models/resnet8_geo.py); outputs inside the extension;
experiment registry with resume by default; the test split is NOT evaluated here (only by a later, separate final
test after the configurations are frozen), stricter than flow.train which evaluates test at the end.

  scripts/satx train --dataset eurosat_rgb --filters 16 --seed 0 --exp_id rgb_f16_s0
  scripts/satx train ... --epochs 1 --max_steps 50 --smoke   (feasibility: writes under 04_Experiments/<ds>/_smoke/)

Registry: 04_Experiments/<Dataset>/<exp_id>/{config.json, status.json, result.json}; checkpoints in
05_Checkpoints/<Dataset>/<exp_id>/{ckpt.pt, final.pt}. A COMPLETED experiment is never rerun (--force overrides);
an interrupted one resumes from ckpt.pt when the configuration is identical.
"""
import argparse
import json
import os
import socket
import time
from pathlib import Path

import torch
import torch.nn as nn

from dataloaders.eurosat import info, load
from flow.data import augment
from flow.models import calibrate_inner_bn, init_from_dense
from models.resnet8_geo import ResNet8Geo, count_mults, slot_ranks

SATX = Path(os.environ["SATX_ROOT"])


EXP_ROOT = Path(os.environ.get("SATX_EXP_ROOT") or SATX / "04_Experiments")  # overridden by the co-design campaign
CKPT_ROOT = Path(os.environ.get("SATX_CKPT_ROOT") or SATX / "05_Checkpoints")


def exp_paths(dataset, group, exp_id):
    d = info(dataset)["dir"]
    return EXP_ROOT / d / group / exp_id, CKPT_ROOT / d / group / exp_id


def init_dir(dataset, init):
    """--init as in flow.train ('runs/resnet8_f24_s0'): relative paths live under the dataset's pipeline root"""
    p = Path(init)
    return p if p.is_absolute() else CKPT_ROOT / info(dataset)["dir"] / "pipeline" / p


@torch.no_grad()
def evaluate(model, x, y, bs=1000):
    model.eval()
    correct, loss_sum = 0, 0.0
    ce = nn.CrossEntropyLoss(reduction="sum")
    for i in range(0, len(x), bs):
        logits = model(x[i:i + bs].float().contiguous(memory_format=torch.channels_last))
        loss_sum += ce(logits, y[i:i + bs]).item()
        correct += (logits.argmax(1) == y[i:i + bs]).sum().item()
    return loss_sum / len(x), correct / len(x)


def write_json(p, d):
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(d, indent=2))
    tmp.replace(p)


def main(args):
    cfg = {k: v for k, v in vars(args).items() if k not in ("force", "smoke")}
    exp_dir, ck_dir = exp_paths(args.dataset, "_smoke" if args.smoke else args.group, args.exp_id)
    exp_dir.mkdir(parents=True, exist_ok=True)
    ck_dir.mkdir(parents=True, exist_ok=True)
    status_p, cfg_p = exp_dir / "status.json", exp_dir / "config.json"
    if cfg_p.exists() and json.loads(cfg_p.read_text()) != cfg and not args.force:
        raise SystemExit(f"{args.exp_id}: config differs from the registered one ({cfg_p}); use a new exp_id")
    if status_p.exists() and json.loads(status_p.read_text()).get("state") == "COMPLETED" and not args.force:
        print(f"{args.exp_id}: already COMPLETED, not rerun ({exp_dir / 'result.json'})")
        return
    write_json(cfg_p, cfg)
    status = {"exp_id": args.exp_id, "state": "RUNNING", "pid": os.getpid(), "host": socket.gethostname(),
              "unit": os.environ.get("SATX_UNIT"), "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    write_json(status_p, status)

    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = load(args.dataset, device)
    x_tr, y_tr = data["train"]
    c, h, _ = info(args.dataset)["shape"]
    mk = lambda **kw: ResNet8Geo(args.filters, c, h, info(args.dataset)["classes"], **kw)  # noqa: E731
    model = mk(kind=args.kind, mults_ratio=args.mults_ratio, rank_multiple=args.rank_multiple, layers=args.layers or None,
               **({"stem": args.stem} if args.stem != "dense" else {}))
    mults, spec = count_mults(model), slot_ranks(model)
    model = model.to(device)
    ckpt_path = ck_dir / "ckpt.pt"
    if args.init and not ckpt_path.exists():
        dense = mk().to(device)
        dense.load_state_dict(torch.load(init_dir(args.dataset, args.init) / "final.pt", map_location=device))
        init_from_dense(model, dense)
        calibrate_inner_bn(model, x_tr[:2000])
    model = model.to(memory_format=torch.channels_last)

    conv_w = [m.weight for m in model.modules() if isinstance(m, nn.Conv2d)]
    conv_ids = {id(p) for p in conv_w}
    rest = [p for p in model.parameters() if id(p) not in conv_ids]
    opt = torch.optim.Adam([{"params": conv_w, "weight_decay": 2 * args.l2}, {"params": rest, "weight_decay": 0.0}],
                           lr=args.lr)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda e: args.lr_decay ** e)
    ce = nn.CrossEntropyLoss()
    history, start_epoch, elapsed_before = [], 1, 0.0
    if ckpt_path.exists():  # resume (configuration checked above)
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        torch.set_rng_state(ck["rng_cpu"].cpu())
        if torch.cuda.is_available() and ck["rng_cuda"] is not None:
            torch.cuda.set_rng_state(ck["rng_cuda"].cpu())
        history, start_epoch, elapsed_before = ck["history"], ck["epoch"] + 1, ck["elapsed_sec"]
        print(f"resumed from epoch {ck['epoch']}", flush=True)
    t0 = time.time()
    steps_per_epoch = (len(x_tr) + args.batch_size - 1) // args.batch_size
    try:
        for epoch in range(start_epoch, args.epochs + 1):
            model.train()
            perm = torch.randperm(len(x_tr), device=device)
            loss_sum, correct, te = 0.0, 0, time.time()
            n_steps = min(steps_per_epoch, args.max_steps or steps_per_epoch)
            for step in range(n_steps):
                idx = perm[step * args.batch_size:(step + 1) * args.batch_size]
                xb = augment(x_tr[idx].float()).contiguous(memory_format=torch.channels_last)
                yb = y_tr[idx]
                logits = model(xb)
                loss = ce(logits, yb)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                loss_sum += loss.detach() * len(idx)
                correct += (logits.argmax(1) == yb).sum()
            sched.step()
            if device.type == "cuda":
                torch.cuda.synchronize()
            seen = min(len(x_tr), n_steps * args.batch_size)
            row = {"epoch": epoch, "lr": opt.param_groups[0]["lr"], "train_loss": (loss_sum / seen).item(),
                   "train_acc": (correct / seen).item(), "epoch_sec": time.time() - te,
                   "steps": n_steps, "elapsed_sec": elapsed_before + time.time() - t0}
            if epoch % args.eval_every == 0 or epoch == args.epochs:
                row["val_loss"], row["val_acc"] = evaluate(model, *data["val"])
            history.append(row)
            print(json.dumps(row), flush=True)
            if args.ckpt_every and epoch % args.ckpt_every == 0 and epoch < args.epochs:
                tmp = ckpt_path.with_suffix(".tmp")
                torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                            "rng_cpu": torch.get_rng_state(),
                            "rng_cuda": torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
                            "epoch": epoch, "history": history, "elapsed_sec": row["elapsed_sec"]}, tmp)
                tmp.replace(ckpt_path)
                write_json(status_p, {**status, "last_checkpoint_epoch": epoch})
    except BaseException as e:
        write_json(status_p, {**status, "state": "FAILED" if not isinstance(e, KeyboardInterrupt) else "INTERRUPTED",
                              "error": repr(e)[:500], "ended_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
        raise

    torch.save(model.state_dict(), ck_dir / "final.pt")  # final-epoch weights; no checkpoint selection
    result = {"model": "ResNet8Geo", "dataset": args.dataset, "input_shape": [c, h, h], "filters": args.filters,
              "kind": args.kind, "mults_ratio": args.mults_ratio, "rank_multiple": args.rank_multiple,
              "layers": args.layers or None, "slot_ranks": spec, "init": args.init or None, "mults_per_image": mults,
              **({"stem": args.stem} if args.stem != "dense" else {}),
              "seed": args.seed, "params": sum(p.numel() for p in model.parameters()), "epochs": args.epochs,
              "max_steps": args.max_steps, "batch_size": args.batch_size, "lr": args.lr, "lr_decay": args.lr_decay,
              "l2": args.l2, "device": str(device), "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
              "torch": torch.__version__, "final_val_acc": history[-1].get("val_acc"), "test_acc": None,
              "test_note": "test split not evaluated during training (final test only after freezing)",
              "elapsed_sec": elapsed_before + time.time() - t0, "history": history}
    write_json(exp_dir / "result.json", result)
    write_json(status_p, {**status, "state": "COMPLETED", "ended_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
    print(f"DONE {args.exp_id} f={args.filters} {spec} params={result['params']} mults={mults} "
          f"val={result['final_val_acc']}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True, help="eurosat_rgb | eurosat_ms_<variant> (dataloaders.eurosat.info)")
    p.add_argument("--exp_id", required=True)
    p.add_argument("--group", default="", help="registry subdirectory, e.g. pipeline/runs (original layout)")
    p.add_argument("--filters", type=int, default=16)
    p.add_argument("--kind", choices=["dense", "spatial", "filter"], default="dense")
    p.add_argument("--mults_ratio", type=float, default=1.0)
    p.add_argument("--rank_multiple", type=int, default=1)
    p.add_argument("--layers", default="")
    p.add_argument("--init", default="", help="dense experiment checkpoint dir (05_Checkpoints/...) of the same width")
    p.add_argument("--stem", default="dense", help="conv0 structure: dense | pw<r> | fsvd<r> (co-design campaign)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=500)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--lr_decay", type=float, default=0.99)
    p.add_argument("--l2", type=float, default=1e-4)
    p.add_argument("--eval_every", type=int, default=10)
    p.add_argument("--max_steps", type=int, default=0)
    p.add_argument("--ckpt_every", type=int, default=10)
    p.add_argument("--smoke", action="store_true", help="feasibility run: registry under _smoke/")
    p.add_argument("--force", action="store_true")
    main(p.parse_args())
