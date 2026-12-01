"""Train one model with one seed and evaluate it on the fixed test records.

    python train.py --variant decoupled --seed 20261112
    python train.py --variant selective --seed 20261112 --oracle-gate 0.01 --oracle-out 1
    python train.py --variant selective --seed 1 --smoke

Writes runs/<tag>/<variant>_s<seed>/ckpt.pt, log.csv, and summary.json. The tag is built from the settings.
"""
import argparse
import csv
import json
import os
import time

import numpy as np
import torch

import sim
from baselines import BASELINES
from common import build_model
from common import dilate
from common import predict
from common import rmse
from common import to_norm
from model import VARIANTS
from model import n_params


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True, choices=VARIANTS + BASELINES)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--snr", type=float, default=12.0, help="training SNR (dB)")
    ap.add_argument("--snr-mix", type=float, nargs="+", default=None,
                    help="mixed-SNR training: these SNRs in equal shares, assigned to records at random")
    ap.add_argument("--train-clean", action="store_true", help="train without interference")
    ap.add_argument("--p-interf", type=float, default=0.5, help="share of training records with interference")
    ap.add_argument("--select-b", action="store_true", help="input-dependent input matrix")
    ap.add_argument("--inject", choices=["zoh", "euler"], default="zoh")
    ap.add_argument("--readout", choices=["power", "last"], default="power")
    ap.add_argument("--dt-kernel", type=int, default=7, help="kernel length of the step-size network")
    ap.add_argument("--dt-lookahead", type=int, default=0, help="samples the step-size network sees ahead")
    ap.add_argument("--dt-lr-mult", type=float, default=1.0, help="learning-rate factor of the step-size network")
    ap.add_argument("--dt-init", type=float, default=1.0, help="Mamba-style initial step size")
    ap.add_argument("--oracle-gate", type=float, default=0.0, help="step size inside the true burst; 0 = off")
    ap.add_argument("--oracle-guard", type=int, default=16, help="samples added on each side of the burst")
    ap.add_argument("--oracle-out", type=float, default=0.0, help="step size outside the burst; 0 = network")
    ap.add_argument("--save-epochs", type=int, nargs="*", default=[], help="also save these epochs (0 = initial)")
    ap.add_argument("--no-eval", action="store_true", help="skip the test evaluation")
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--patience", type=int, default=25)
    ap.add_argument("--n-train", type=int, default=6000, help="new records per epoch")
    ap.add_argument("--n-val", type=int, default=2000)
    ap.add_argument("--n-test", type=int, default=2000)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--chunk", type=int, default=32)
    ap.add_argument("--eval-snrs", type=float, nargs="+", default=[6.0, 12.0, 18.0])
    ap.add_argument("--tag", default=None)
    ap.add_argument("--out", default="runs")
    ap.add_argument("--data", default="data")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--force", action="store_true", help="retrain a finished run")
    ap.add_argument("--smoke", action="store_true", help="tiny run to check the pipeline")
    args = ap.parse_args()
    if args.smoke:
        args.epochs = 2
        args.patience = 2
        args.n_train = 256
        args.n_val = 256
        args.n_test = 200
        args.data = os.path.join(args.data, "smoke")
    if args.tag is None:
        args.tag = default_tag(args)
    return args


def default_tag(args):
    if args.snr_mix:
        tag = f"snrmix{min(args.snr_mix):g}-{max(args.snr_mix):g}"
        if args.n_train != 6000:
            tag += f"_n{args.n_train}"
    else:
        tag = f"snr{args.snr:g}"
    parts = [
        (args.train_clean, "_cleantrain"),
        (args.select_b, "_selb"),
        (args.inject == "euler", "_euler"),
        (args.dt_lr_mult != 1.0, f"_dtlr{args.dt_lr_mult:g}"),
        (args.dt_init != 1.0, f"_dtinit{args.dt_init:g}"),
        (bool(args.oracle_gate), f"_oracle{args.oracle_gate:g}"),
        (bool(args.oracle_gate and args.oracle_out), f"_out{args.oracle_out:g}"),
        (args.dt_kernel != 7, f"_k{args.dt_kernel}"),
        (bool(args.dt_lookahead), f"_la{args.dt_lookahead}"),
        (args.smoke, "_smoke"),
    ]
    for part in parts:
        if part[0]:
            tag += part[1]
    return tag


def make_optimizer(model, args):
    """AdamW without weight decay on the SSM core and with its own learning rate for the step-size network."""
    ssm_ids = {id(p) for p in model.ssm_params()}
    dt_ids = {id(p) for p in model.dt_params()}
    groups = [
        {"params": [p for p in model.parameters() if id(p) in ssm_ids], "weight_decay": 0.0},
        {"params": [p for p in model.parameters() if id(p) not in ssm_ids | dt_ids], "weight_decay": args.wd},
    ]
    if dt_ids:
        groups.append({"params": [p for p in model.parameters() if id(p) in dt_ids], "weight_decay": args.wd,
                       "lr": args.lr * args.dt_lr_mult})
    return torch.optim.AdamW(groups, lr=args.lr)


def snr_draw(args, rng, n):
    """Per-record SNRs: equal shares of --snr-mix in random order, or the single training SNR."""
    if not args.snr_mix:
        return args.snr
    s = np.resize(np.asarray(args.snr_mix, dtype=np.float64), n)
    rng.shuffle(s)
    return s


def gate_settings(args, burst):
    """Forward arguments of the oracle gate for records with this burst mask (empty when the gate is off)."""
    if not args.oracle_gate:
        return {}
    out = {"gate": dilate(burst, args.oracle_guard), "gate_eps": args.oracle_gate}
    if args.oracle_out:
        out["gate_out"] = args.oracle_out
    return out


def copy_state(model, cpu=False):
    """Detached copy of the model parameters (on the CPU, or cloned on their device)."""
    state = model.state_dict()
    if cpu:
        return {k: state[k].detach().cpu() for k in state}
    return {k: state[k].detach().clone() for k in state}


def train(model, args, dev, run_path):
    """Train with early stopping on the validation RMSE; returns the best state and the training record."""
    p_interf = args.p_interf
    if args.train_clean:
        p_interf = 0.0
    optimizer = make_optimizer(model, args)
    val_snr = snr_draw(args, np.random.default_rng(sim.VAL_SEED + 1), args.n_val)
    val = sim.generate(np.random.default_rng(sim.VAL_SEED), args.n_val, val_snr, p_interf=p_interf)
    val_gate = gate_settings(args, val["burst"])
    data_rng = np.random.default_rng(args.seed)

    def snapshot(epoch):
        if epoch in args.save_epochs:
            state = copy_state(model, cpu=True)
            torch.save({"state_dict": state, "args": vars(args), "epoch": epoch},
                       os.path.join(run_path, f"ckpt_ep{epoch}.pt"))

    snapshot(0)
    best = float("inf")
    best_state = None
    bad = 0
    n_skip = 0
    epoch = 0
    with open(os.path.join(run_path, "log.csv"), "w", newline="") as log:
        writer = csv.writer(log)
        writer.writerow(["epoch", "train_loss", "val_rmse_m", "val_dt_mean", "sec"])
        for epoch in range(1, args.epochs + 1):
            t0 = time.time()
            snr = snr_draw(args, data_rng, args.n_train)
            d = sim.generate(data_rng, args.n_train, snr, p_interf=p_interf)
            X = torch.from_numpy(d["x"]).to(dev)
            Y = torch.from_numpy(to_norm(d["R"])).to(dev)
            gate = gate_settings(args, d["burst"])
            if gate:
                gate["gate"] = torch.from_numpy(gate["gate"]).to(dev)
            model.train()
            total = 0.0
            for i in range(0, args.n_train, args.bs):
                kwargs = dict(gate)
                if gate:
                    kwargs["gate"] = gate["gate"][i:i + args.bs]
                y = model(X[i:i + args.bs], **kwargs)
                loss = torch.mean((y - Y[i:i + args.bs]) ** 2)
                if not torch.isfinite(loss):
                    n_skip += 1
                    continue
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                total += loss.item() * len(y)
            out = predict(model, val["x"], dev, **val_gate)
            val_rmse = rmse(out["pred"].astype(np.float64) - val["R"])
            writer.writerow([epoch, total / args.n_train, val_rmse, float(out["dt"].mean()),
                             round(time.time() - t0, 2)])
            log.flush()
            mark = ""
            if val_rmse < best:
                best = val_rmse
                bad = 0
                mark = " *"
                best_state = copy_state(model)
            else:
                bad += 1
            print(f"epoch {epoch:3d} loss {total / args.n_train:.4f} val {val_rmse:7.3f} m "
                  f"dt {out['dt'].mean():.3f} ({time.time() - t0:.1f} s){mark}", flush=True)
            snapshot(epoch)
            if bad >= args.patience:
                print(f"early stop at epoch {epoch}")
                break
    if best_state is None:
        best_state = copy_state(model)
    return {"best_state": best_state, "best": best, "epochs": epoch, "skipped": n_skip}


def evaluate(model, args, dev):
    """Test RMSE per SNR and condition, with the learned step size and with the step size fixed at one."""
    rmse_learned = {}
    rmse_dt1 = {}
    fixed_dt = args.variant not in BASELINES and args.variant != "lti"
    for snr in args.eval_snrs:
        ts = sim.load_or_make_testset(args.data, snr, args.n_test)
        key = f"{snr:g}"
        rmse_learned[key] = {}
        rmse_dt1[key] = {}
        for c in sim.COND_NAMES:
            x = ts[f"{c}/x"]
            R = ts[f"{c}/R"]
            pred = predict(model, x, dev, **gate_settings(args, ts[f"{c}/burst"]))["pred"]
            pred1 = pred
            if fixed_dt:
                pred1 = predict(model, x, dev, force_dt=1.0)["pred"]
            rmse_learned[key][c] = rmse(pred.astype(np.float64) - R)
            rmse_dt1[key][c] = rmse(pred1.astype(np.float64) - R)
        line = ", ".join(f"{c} {rmse_learned[key][c]:.2f}" for c in sim.COND_NAMES)
        print(f"test SNR {key} dB: {line}")
    return {"rmse": rmse_learned, "rmse_dt1": rmse_dt1}


def main():
    args = parse_args()
    run_path = os.path.join(args.out, args.tag, f"{args.variant}_s{args.seed}")
    os.makedirs(run_path, exist_ok=True)
    if os.path.exists(os.path.join(run_path, "summary.json")) and not args.force:
        print(f"skip {run_path}: already finished")
        return
    if args.threads:
        torch.set_num_threads(args.threads)
    if args.device == "auto":
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        dev = torch.device(args.device)
    torch.manual_seed(args.seed)
    model = build_model(vars(args)).to(dev)
    print(f"{args.variant} seed {args.seed}: {n_params(model)} parameters on {dev} -> {run_path}")
    result = train(model, args, dev, run_path)
    model.load_state_dict(result["best_state"])
    torch.save({"state_dict": result["best_state"], "args": vars(args)}, os.path.join(run_path, "ckpt.pt"))
    oracle_on = bool(args.oracle_gate)
    summary = {
        "variant": args.variant, "seed": args.seed, "tag": args.tag, "params": n_params(model),
        "best_val_rmse": result["best"], "epochs_run": result["epochs"],
        "skipped_nonfinite_steps": result["skipped"], "oracle_gate": args.oracle_gate,
        "oracle_guard": args.oracle_guard if oracle_on else None,
        "oracle_out": args.oracle_out if (oracle_on and args.oracle_out) else None,
        "rmse": {}, "rmse_dt1": {},
    }
    if args.no_eval:
        summary["saved_epochs"] = sorted(args.save_epochs)
    else:
        summary.update(evaluate(model, args, dev))
    with open(os.path.join(run_path, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)


if __name__ == "__main__":
    main()
