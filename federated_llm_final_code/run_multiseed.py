"""
Runs both FedAvg and q-FFL across multiple seeds and reports mean/std of
final-round accuracy per node -- needed to tell whether the XiTsonga
below-baseline result is a robust effect or single-seed noise.

Usage:
    python run_multiseed.py --rounds 8 --local-epochs 1 --q 2.0 --seeds 0 1 2
"""
import argparse
import json
import os
import subprocess
import sys
from collections import defaultdict
import numpy as np


def run_one(mode, rounds, local_epochs, q, seed):
    out_path = f"results/metrics_{mode}_seed{seed}.json"
    cmd = [
        sys.executable, "run_experiment.py",
        "--mode", mode, "--rounds", str(rounds), "--local-epochs", str(local_epochs),
        "--seed", str(seed),
    ]
    if mode == "qffl":
        cmd += ["--q", str(q)]
    print(f"\n>>> Running: {' '.join(cmd)}")
    subprocess.run(cmd, check=True)
    default_out = f"results/metrics_{mode}.json"
    os.replace(default_out, out_path)
    return out_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=8)
    ap.add_argument("--local-epochs", type=int, default=1)
    ap.add_argument("--q", type=float, default=2.0)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = ap.parse_args()

    os.makedirs("results", exist_ok=True)
    summary = defaultdict(lambda: defaultdict(list))  # summary[mode][node] = [final_acc_per_seed]

    for mode in ["fedavg", "qffl"]:
        for seed in args.seeds:
            path = run_one(mode, args.rounds, args.local_epochs, args.q, seed)
            with open(path) as f:
                hist = json.load(f)
            last_round = hist["rounds"][-1]["per_node"]
            for entry in last_round:
                summary[mode][entry["node"]].append(entry["val_acc"])

    print("\n" + "=" * 60)
    print(f"Final-round accuracy, mean ± std over seeds {args.seeds}")
    print("=" * 60)
    all_nodes = sorted(summary["fedavg"].keys())
    for node in all_nodes:
        fa = np.array(summary["fedavg"][node])
        qf = np.array(summary["qffl"][node])
        print(f"{node:10s} | FedAvg: {fa.mean():.3f} ± {fa.std():.3f}  | "
              f"q-FFL: {qf.mean():.3f} ± {qf.std():.3f}  | "
              f"diff (q-FFL - FedAvg): {qf.mean() - fa.mean():+.3f}")

    with open("results/multiseed_summary.json", "w") as f:
        json.dump({m: {n: v for n, v in d.items()} for m, d in summary.items()}, f, indent=2)
    print("\nSaved results/multiseed_summary.json")


if __name__ == "__main__":
    main()
