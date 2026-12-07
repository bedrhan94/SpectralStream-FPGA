"""
TB1 training-budget pilot (01_Protocols/SO2SAT_TB1_PROTOCOL.md): float training with snapshots, V3-only.

The loop is the one of Satellite_Extension/02_Software/training/train_geo.py (same model, optimizer, coupled L2, MLPerf
augmentation, LambdaLR lr * d^epoch, batch, BN), with three differences:
  - VAL is evaluated after every epoch (learning curve; no checkpoint selection from it);
  - at every epoch in --snapshots the weights are written as a complete pipeline run
    runs/<exp_id>_e<EEE>/{config,result,status}.json + 05_Checkpoints/.../final.pt, usable by `pipe qat --run`;
  - train accuracy on a fixed 20,000-image TRAIN subset without augmentation is recorded at every snapshot
    (generalization gap).
Because the schedule d^epoch does not depend on the total budget, the snapshot at epoch E is the model a separate
E-epoch run would give (up to GPU non-determinism); epoch 5 reproduces the S1 budget.

  v3x train_budget ... (see scripts/enqueue_tb1.py)
"""
import argparse
import json
import os
import socket
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn

SATX = Path(os.environ["SATX_ROOT"])
sys.path.insert(0, str(Path(os.environ["SS_ROOT"]) / "software/training"))
from dataloaders.eurosat import info, load  # noqa: E402
from flow.data import augment  # noqa: E402
from models.resnet8_geo import ResNet8Geo, count_mults, slot_ranks  # noqa: E402
from train_geo import evaluate, exp_paths, write_json  # noqa: E402


def snapshot(args, model, history, epoch, spec, mults, c, h, device, train_eval):
    sid = f"{args.exp_id}_e{epoch:03d}"
    exp_dir, ck_dir = exp_paths(args.dataset, args.group, sid)
    exp_dir.mkdir(parents=True, exist_ok=True)
    ck_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), ck_dir / "final.pt")
    cfg = {k: v for k, v in vars(args).items() if k not in ("force",)} | {"epochs": epoch, "snapshot_of": args.exp_id}
    write_json(exp_dir / "config.json", cfg)
    res = {"model": "ResNet8Geo", "dataset": args.dataset, "input_shape": [c, h, h], "filters": args.filters,
           "kind": args.kind, "mults_ratio": args.mults_ratio, "rank_multiple": args.rank_multiple,
           "layers": args.layers or None, "slot_ranks": spec, "init": None, "mults_per_image": mults,
           **({"stem": args.stem} if args.stem != "dense" else {}),
           "seed": args.seed, "params": sum(p.numel() for p in model.parameters()), "epochs": epoch,
           "schedule_epochs": args.epochs, "snapshot_of": args.exp_id, "max_steps": 0, "batch_size": args.batch_size,
           "lr": args.lr, "lr_decay": args.lr_decay, "l2": args.l2, "device": str(device),
           "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None, "torch": torch.__version__,
           "final_val_acc": history[-1]["val_acc"], "train_eval_acc": train_eval, "test_acc": None,
           "test_note": "test split not evaluated (sealed until V3_FREEZE)", "history": history}
    write_json(exp_dir / "result.json", res)
    write_json(exp_dir / "status.json", {"exp_id": sid, "state": "COMPLETED", "snapshot_of": args.exp_id,
                                         "ended_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})


def main(args):
    snaps = sorted({int(s) for s in args.snapshots.split(",")} | {args.epochs})
    cfg = {k: v for k, v in vars(args).items() if k not in ("force",)}
    exp_dir, ck_dir = exp_paths(args.dataset, args.group, args.exp_id)
    exp_dir.mkdir(parents=True, exist_ok=True)
    ck_dir.mkdir(parents=True, exist_ok=True)
    status_p, cfg_p = exp_dir / "status.json", exp_dir / "config.json"
    if cfg_p.exists() and json.loads(cfg_p.read_text()) != cfg and not args.force:
        raise SystemExit(f"{args.exp_id}: config differs from the registered one ({cfg_p})")
    if status_p.exists() and json.loads(status_p.read_text()).get("state") == "COMPLETED" and not args.force:
        print(f"{args.exp_id}: already COMPLETED")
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
    g = torch.Generator().manual_seed(12345)  # fixed TRAIN subset for the generalization gap (no augmentation)
    sub = torch.randperm(len(x_tr), generator=g)[:20000].to(x_tr.device)
    c, h, _ = info(args.dataset)["shape"]
    model = ResNet8Geo(args.filters, c, h, info(args.dataset)["classes"], kind=args.kind, mults_ratio=args.mults_ratio,
                       rank_multiple=args.rank_multiple, layers=args.layers or None,
                       **({"stem": args.stem} if args.stem != "dense" else {}))
    mults, spec = count_mults(model), slot_ranks(model)
    model = model.to(device).to(memory_format=torch.channels_last)
    conv_w = [m.weight for m in model.modules() if isinstance(m, nn.Conv2d)]
    conv_ids = {id(p) for p in conv_w}
    rest = [p for p in model.parameters() if id(p) not in conv_ids]
    opt = torch.optim.Adam([{"params": conv_w, "weight_decay": 2 * args.l2}, {"params": rest, "weight_decay": 0.0}],
                           lr=args.lr)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda e: args.lr_decay ** e)
    ce = nn.CrossEntropyLoss()
    ckpt_path = ck_dir / "ckpt.pt"
    history, start_epoch, elapsed_before = [], 1, 0.0
    if ckpt_path.exists():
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
    spe = (len(x_tr) + args.batch_size - 1) // args.batch_size
    try:
        for epoch in range(start_epoch, args.epochs + 1):
            model.train()
            perm = torch.randperm(len(x_tr), device=device)
            loss_sum, correct, te = 0.0, 0, time.time()
            for step in range(spe):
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
            row = {"epoch": epoch, "lr": opt.param_groups[0]["lr"], "train_loss": (loss_sum / len(x_tr)).item(),
                   "train_acc": (correct / len(x_tr)).item(), "epoch_sec": time.time() - te,
                   "elapsed_sec": elapsed_before + time.time() - t0}
            row["val_loss"], row["val_acc"] = evaluate(model, *data["val"])
            if epoch in snaps:
                row["train_eval_loss"], row["train_eval_acc"] = evaluate(model, x_tr[sub], y_tr[sub])
            history.append(row)
            print(json.dumps(row), flush=True)
            if epoch in snaps:
                snapshot(args, model, history, epoch, spec, mults, c, h, device, row["train_eval_acc"])
            if epoch % args.ckpt_every == 0 and epoch < args.epochs:
                tmp = ckpt_path.with_suffix(".tmp")
                torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                            "rng_cpu": torch.get_rng_state(),
                            "rng_cuda": torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
                            "epoch": epoch, "history": history, "elapsed_sec": row["elapsed_sec"]}, tmp)
                tmp.replace(ckpt_path)
    except BaseException as e:
        write_json(status_p, {**status, "state": "FAILED" if not isinstance(e, KeyboardInterrupt) else "INTERRUPTED",
                              "error": repr(e)[:500], "ended_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
        raise
    write_json(exp_dir / "result.json", {"exp_id": args.exp_id, "dataset": args.dataset, "slot_ranks": spec,
                                         "stem": args.stem, "filters": args.filters, "seed": args.seed,
                                         "epochs": args.epochs, "snapshots": snaps, "lr_decay": args.lr_decay,
                                         "elapsed_sec": elapsed_before + time.time() - t0, "history": history})
    if ckpt_path.exists():
        ckpt_path.unlink()  # the snapshots hold the weights; the resume checkpoint is not needed after completion
    write_json(status_p, {**status, "state": "COMPLETED", "ended_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
    print(f"DONE {args.exp_id} snapshots={snaps} val={[r['val_acc'] for r in history if r['epoch'] in snaps]}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True)
    p.add_argument("--exp_id", required=True)
    p.add_argument("--group", default="pipeline/runs")
    p.add_argument("--filters", type=int, default=16)
    p.add_argument("--kind", choices=["dense", "spatial", "filter"], default="dense")
    p.add_argument("--mults_ratio", type=float, default=1.0)
    p.add_argument("--rank_multiple", type=int, default=1)
    p.add_argument("--layers", default="")
    p.add_argument("--stem", default="dense")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--snapshots", default="5,20,50")
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--lr_decay", type=float, default=0.93)
    p.add_argument("--l2", type=float, default=1e-4)
    p.add_argument("--ckpt_every", type=int, default=5)
    p.add_argument("--force", action="store_true")
    main(p.parse_args())
