"""Every training run of the paper, grouped by experiment, run with several workers on one GPU.

    python experiments.py --list
    python experiments.py placements oracle --workers 2
    python experiments.py all

Finished runs are skipped by train.py, so an interrupted queue can be restarted.
"""
import argparse
import os
import queue
import subprocess
import sys
import threading
import time

from common import SEEDS3
from common import SEEDS5

PLACEMENTS = ["selective", "decoupled", "decay_sel", "rot_sel"]
ORACLE = ["--oracle-gate", "0.01", "--oracle-out", "1"]
MIXED_SNRS = [str(x) for x in range(0, 22, 3)]
MIXED = ["--snr-mix"] + MIXED_SNRS + ["--n-train", "10000", "--eval-snrs"] + MIXED_SNRS
LOOKAHEAD = ["--dt-kernel", "23", "--dt-lookahead", "16"]
WIDE = ["--dt-kernel", "23"]
TRAJECTORY_EPOCHS = ["0", "1", "2", "3", "5", "10", "20", "30"]


def jobs(variants, seeds, extra=None):
    out = []
    for s in seeds:
        for v in variants:
            out.append(["--variant", v, "--seed", str(s)] + (extra or []))
    return out


def experiment_list():
    """Name of each experiment and the train.py arguments of its runs."""
    trajectory = ["--tag", "snr12_traj", "--epochs", "30", "--patience", "1000", "--no-eval", "--save-epochs"]
    return {
        "placements": jobs(PLACEMENTS, SEEDS5),
        "lti": jobs(["lti"], SEEDS5),
        "clean_training": jobs(["lti", "selective", "decoupled"], SEEDS3, ["--train-clean"]),
        "training_snr": jobs(["selective", "decoupled"], SEEDS3, ["--snr", "6"])
        + jobs(["selective", "decoupled"], SEEDS3, ["--snr", "18"]),
        "fairness": jobs(["selective"], SEEDS3, ["--dt-lr-mult", "0.1"])
        + jobs(["selective"], SEEDS3, ["--dt-init", "0.01"]),
        "oracle_inside": jobs(["selective", "decoupled"], SEEDS3, ["--oracle-gate", "0.01"]),
        "oracle": jobs(PLACEMENTS, SEEDS3, ORACLE),
        "trajectories": jobs(PLACEMENTS, SEEDS3, trajectory + TRAJECTORY_EPOCHS),
        "final_state": jobs(PLACEMENTS, SEEDS3, ["--readout", "last", "--tag", "snr12_last"])
        + jobs(PLACEMENTS, SEEDS3, ["--readout", "last"] + ORACLE + ["--tag", "snr12_oracle0.01_out1_last"]),
        "euler": jobs(PLACEMENTS, SEEDS5, ["--inject", "euler"])
        + jobs(PLACEMENTS, SEEDS3, ["--inject", "euler"] + ORACLE),
        "input_matrix": jobs(["selective", "decoupled"], SEEDS3, ["--select-b"]),
        "lookahead": jobs(["decoupled", "selective"], SEEDS3, LOOKAHEAD) + jobs(["decoupled"], SEEDS3, WIDE)
        + jobs(["decoupled"], SEEDS3, ["--snr", "6"] + LOOKAHEAD) + jobs(["decoupled"], SEEDS3, ["--snr", "6"] + WIDE),
        "baselines": jobs(["cnn", "gru", "tfm", "resnet", "mlp"], SEEDS3),
        "mixed": jobs(["decoupled", "selective", "resnet", "mlp256", "gru", "tfm", "cnn"], SEEDS3, MIXED)
        + jobs(["decoupled"], SEEDS3, MIXED + LOOKAHEAD) + jobs(["decoupled"], SEEDS3, MIXED + WIDE),
        "mamba3": jobs(["m3_sel", "m3_dec", "m3_selA", "m3_decA", "m3_selS", "m3_decS"], SEEDS3,
                       ["--tag", "snr12_m3"]),
        "sparc": jobs(["sparc", "sparc_nc", "sparc_st", "sparc_ro"], SEEDS3, ["--tag", "snr12_sparc"])
        + jobs(["sparc", "sparc_nc", "sparc_st", "sparc_ro"], SEEDS3, MIXED),
    }


def run_queue(job_args, workers):
    q = queue.Queue()
    for j in job_args:
        q.put(j)
    os.makedirs("logs", exist_ok=True)
    lock = threading.Lock()
    done = [0]
    t_start = time.time()

    def worker():
        while True:
            try:
                args = q.get_nowait()
            except queue.Empty:
                return
            name = "_".join(a.lstrip("-") for a in args[:4])
            with open(os.path.join("logs", f"{name}_{time.time_ns()}.log"), "w") as log:
                code = subprocess.call([sys.executable, "-u", "train.py"] + args, stdout=log,
                                       stderr=subprocess.STDOUT)
            with lock:
                done[0] += 1
                hours = (time.time() - t_start) / 3600
                print(f"{done[0]}/{len(job_args)} {' '.join(args)} exit {code} ({hours:.2f} h)", flush=True)

    threads = [threading.Thread(target=worker) for _ in range(workers)]
    for t in threads:
        t.start()
        time.sleep(5)
    for t in threads:
        t.join()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*", help="experiments to run, or all")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    table = experiment_list()
    if args.list or not args.names:
        for name in table:
            print(f"{name:15s} {len(table[name]):3d} runs")
        return
    names = list(table) if args.names == ["all"] else args.names
    selected = []
    for name in names:
        selected += table[name]
    run_queue(selected, args.workers)


if __name__ == "__main__":
    main()
