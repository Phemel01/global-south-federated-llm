"""
Node-scaling experiment for the African AI Sovereignty federated-learning paper.

Question:
    Does adding more African-language/institutional nodes improve the shared model?

Design:
    - Load all available language nodes.
    - Train the global model using only a growing subset of participating nodes.
    - Evaluate every trained global model on the SAME full validation suite
      across all languages, including held-out nodes.
    - Report:
        * mean accuracy across all languages
        * worst-language accuracy
        * seen-node mean accuracy
        * held-out-node mean accuracy
        * per-language final accuracy

Example quick run:
    python run_node_scaling.py --mode fedavg --rounds 5 --n-train 300 --n-val 100 --seeds 0

Paper run:
    python run_node_scaling.py --mode fedavg --rounds 8 --n-train 500 --n-val 150 --seeds 0 1 2

Optional q-FFL comparison:
    python run_node_scaling.py --mode qffl --rounds 8 --n-train 500 --n-val 150 --seeds 0 1 2 --q 2.0
"""
from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, Dataset
import matplotlib.pyplot as plt

from aggregate import fedavg, qffl
from data import load_all_nodes
from model import build_global_model, get_lora_weights, set_lora_weights, load_tokenizer

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class TextDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len=96):
        enc = tokenizer(
            texts,
            truncation=True,
            padding="max_length",
            max_length=max_len,
            return_tensors="pt",
        )
        self.input_ids = enc["input_ids"]
        self.attention_mask = enc["attention_mask"]
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return {
            "input_ids": self.input_ids[idx],
            "attention_mask": self.attention_mask[idx],
            "labels": self.labels[idx],
        }


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def local_train(model, loader, epochs, lr=5e-4, fp16=False):
    model.to(DEVICE)
    model.train()

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    scaler = torch.cuda.amp.GradScaler(enabled=(fp16 and DEVICE.type == "cuda"))

    losses = []
    for _ in range(epochs):
        for batch in loader:
            batch = {k: v.to(DEVICE, non_blocking=True) for k, v in batch.items()}
            opt.zero_grad(set_to_none=True)

            with torch.cuda.amp.autocast(enabled=(fp16 and DEVICE.type == "cuda")):
                out = model(**batch)
                loss = out.loss

            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            losses.append(float(loss.detach().cpu()))

    return float(np.mean(losses)) if losses else 0.0


@torch.no_grad()
def evaluate(model, loader):
    model.to(DEVICE)
    model.eval()

    preds, labels, losses = [], [], []
    for batch in loader:
        batch = {k: v.to(DEVICE, non_blocking=True) for k, v in batch.items()}
        out = model(**batch)
        losses.append(float(out.loss.detach().cpu()))
        preds.extend(out.logits.argmax(dim=-1).cpu().tolist())
        labels.extend(batch["labels"].cpu().tolist())

    if not labels:
        return 0.0, 0.0, 0.0

    acc = accuracy_score(labels, preds)
    macro_f1 = f1_score(labels, preds, average="macro", zero_division=0)
    loss = sum(losses) / max(len(losses), 1)
    return float(acc), float(macro_f1), float(loss)


def build_loaders(nodes, tokenizer, batch_size):
    train_loaders, val_loaders, train_sizes = {}, {}, {}

    for node in nodes:
        train_ds = TextDataset(node.train_texts, node.train_labels, tokenizer)
        val_ds = TextDataset(node.val_texts, node.val_labels, tokenizer)

        train_loaders[node.name] = DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=True,
            pin_memory=(DEVICE.type == "cuda"),
        )
        val_loaders[node.name] = DataLoader(
            val_ds,
            batch_size=batch_size,
            shuffle=False,
            pin_memory=(DEVICE.type == "cuda"),
        )
        train_sizes[node.name] = len(train_ds)

    return train_loaders, val_loaders, train_sizes


def make_node_schedules(node_names: List[str]) -> List[List[str]]:
    """
    Growing participation schedules.
    The order follows the current data.py order:
        high-resource nodes first, then medium-resource, then low-resource.
    This tests what changes as increasingly less-resourced nodes join the federation.
    """
    return [node_names[:k] for k in range(1, len(node_names) + 1)]


def run_one_scale(args, nodes, tokenizer, train_loaders, val_loaders, train_sizes, participants, seed):
    """
    Train a federated model on `participants`, evaluate on all nodes.
    """
    set_seed(seed)

    global_model = build_global_model()
    global_weights = get_lora_weights(global_model)

    participant_nodes = [n for n in nodes if n.name in participants]

    history = {
        "mode": args.mode,
        "seed": seed,
        "participants": participants,
        "num_participants": len(participants),
        "evaluated_nodes": [n.name for n in nodes],
        "rounds": [],
    }

    for r in range(1, args.rounds + 1):
        client_weights = []
        client_losses = []
        sizes = []

        for node in participant_nodes:
            client_model = build_global_model()
            set_lora_weights(client_model, global_weights)

            train_loss = local_train(
                client_model,
                train_loaders[node.name],
                epochs=args.local_epochs,
                fp16=args.fp16,
            )

            client_weights.append(get_lora_weights(client_model))
            client_losses.append(train_loss)
            sizes.append(train_sizes[node.name])

            del client_model
            if DEVICE.type == "cuda":
                torch.cuda.empty_cache()

        if args.mode == "fedavg":
            global_weights = fedavg(client_weights, sizes)
            agg_weights = [s / sum(sizes) for s in sizes]
        else:
            global_weights, agg_weights = qffl(client_weights, sizes, client_losses, q=args.q)

        eval_model = build_global_model()
        set_lora_weights(eval_model, global_weights)

        per_node = []
        for node in nodes:
            acc, macro_f1, loss = evaluate(eval_model, val_loaders[node.name])
            per_node.append({
                "node": node.name,
                "seen_during_training": node.name in participants,
                "val_acc": acc,
                "macro_f1": macro_f1,
                "val_loss": loss,
            })

        accs = [p["val_acc"] for p in per_node]
        seen_accs = [p["val_acc"] for p in per_node if p["seen_during_training"]]
        heldout_accs = [p["val_acc"] for p in per_node if not p["seen_during_training"]]

        history["rounds"].append({
            "round": r,
            "per_node": per_node,
            "participant_train_losses": dict(zip(participants, client_losses)),
            "aggregation_weights": dict(zip(participants, agg_weights)),
            "summary": {
                "mean_acc_all_nodes": float(np.mean(accs)),
                "worst_acc_all_nodes": float(np.min(accs)),
                "fairness_gap_all_nodes": float(np.max(accs) - np.min(accs)),
                "mean_acc_seen_nodes": float(np.mean(seen_accs)) if seen_accs else None,
                "mean_acc_heldout_nodes": float(np.mean(heldout_accs)) if heldout_accs else None,
            },
        })

        del eval_model
        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()

    return history


def flatten_histories(histories):
    rows = []
    final_rows = []

    for hist in histories:
        participants = hist["participants"]
        participants_str = "+".join(participants)
        for rnd in hist["rounds"]:
            summary = rnd["summary"]
            base = {
                "mode": hist["mode"],
                "seed": hist["seed"],
                "num_participants": hist["num_participants"],
                "participants": participants_str,
                "round": rnd["round"],
                **summary,
            }
            rows.append(base)

            if rnd["round"] == hist["rounds"][-1]["round"]:
                for p in rnd["per_node"]:
                    final_rows.append({
                        "mode": hist["mode"],
                        "seed": hist["seed"],
                        "num_participants": hist["num_participants"],
                        "participants": participants_str,
                        "node": p["node"],
                        "seen_during_training": p["seen_during_training"],
                        "final_val_acc": p["val_acc"],
                        "final_macro_f1": p["macro_f1"],
                    })

    return pd.DataFrame(rows), pd.DataFrame(final_rows)


def plot_node_scaling(summary_df, final_df, out_dir: Path):
    # Aggregate final-round metrics over seeds
    final_summary = (
        summary_df.sort_values("round")
        .groupby(["mode", "seed", "num_participants", "participants"], as_index=False)
        .tail(1)
    )

    grouped = (
        final_summary
        .groupby(["mode", "num_participants"], as_index=False)
        .agg(
            mean_acc=("mean_acc_all_nodes", "mean"),
            mean_acc_std=("mean_acc_all_nodes", "std"),
            worst_acc=("worst_acc_all_nodes", "mean"),
            worst_acc_std=("worst_acc_all_nodes", "std"),
            seen_acc=("mean_acc_seen_nodes", "mean"),
            heldout_acc=("mean_acc_heldout_nodes", "mean"),
        )
    )

    # Fig A: mean accuracy vs number of nodes
    plt.figure(figsize=(8, 5))
    for mode in grouped["mode"].unique():
        s = grouped[grouped["mode"] == mode].sort_values("num_participants")
        plt.errorbar(
            s["num_participants"],
            s["mean_acc"],
            yerr=s["mean_acc_std"].fillna(0),
            marker="o",
            label=mode,
        )
    plt.xlabel("Number of participating training nodes")
    plt.ylabel("Mean validation accuracy across all language nodes")
    plt.title("Node scaling: does adding institutions improve the shared model?")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "fig5_node_scaling_mean_accuracy.png", dpi=180)
    plt.close()

    # Fig B: worst-language accuracy vs number of nodes
    plt.figure(figsize=(8, 5))
    for mode in grouped["mode"].unique():
        s = grouped[grouped["mode"] == mode].sort_values("num_participants")
        plt.errorbar(
            s["num_participants"],
            s["worst_acc"],
            yerr=s["worst_acc_std"].fillna(0),
            marker="o",
            label=mode,
        )
    plt.xlabel("Number of participating training nodes")
    plt.ylabel("Worst-language validation accuracy")
    plt.title("Node scaling: worst-language performance")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "fig6_node_scaling_worst_accuracy.png", dpi=180)
    plt.close()

    # Fig C: seen vs held-out performance
    plt.figure(figsize=(8, 5))
    for metric, label, style in [
        ("seen_acc", "Seen nodes", "-"),
        ("heldout_acc", "Held-out nodes", "--"),
    ]:
        # plot first mode only if only one mode is being run; otherwise plot all modes
        for mode in grouped["mode"].unique():
            s = grouped[grouped["mode"] == mode].sort_values("num_participants")
            plt.plot(
                s["num_participants"],
                s[metric],
                style,
                marker="o",
                label=f"{label} ({mode})",
            )
    plt.xlabel("Number of participating training nodes")
    plt.ylabel("Mean validation accuracy")
    plt.title("Seen vs held-out language performance")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "fig7_seen_vs_heldout_accuracy.png", dpi=180)
    plt.close()

    grouped.to_csv(out_dir / "node_scaling_final_summary_mean_std.csv", index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["fedavg", "qffl"], default="fedavg")
    ap.add_argument("--rounds", type=int, default=8)
    ap.add_argument("--local-epochs", type=int, default=1)
    ap.add_argument("--q", type=float, default=2.0)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--n-train", type=int, default=500)
    ap.add_argument("--n-val", type=int, default=150)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--allow-synthetic-fallback", action="store_true")
    ap.add_argument("--fp16", action="store_true")
    args = ap.parse_args()

    out_dir = Path("results") / "node_scaling"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[device] {DEVICE}")
    if DEVICE.type == "cuda":
        print(f"[gpu] {torch.cuda.get_device_name(0)}")
        print(f"[cuda] {torch.version.cuda}")

    tokenizer = load_tokenizer()

    # Load once per script run. Each seed still changes model init and data shuffling during training.
    # The validation split is sampled with seed 0 for a stable evaluation suite.
    nodes = load_all_nodes(
        n_train=args.n_train,
        n_val=args.n_val,
        seed=0,
        allow_synthetic_fallback=args.allow_synthetic_fallback,
    )

    train_loaders, val_loaders, train_sizes = build_loaders(nodes, tokenizer, args.batch_size)
    node_names = [n.name for n in nodes]
    schedules = make_node_schedules(node_names)

    all_histories = []

    for seed in args.seeds:
        for participants in schedules:
            print("\n" + "=" * 80)
            print(f"Mode={args.mode} | seed={seed} | participants={participants}")
            print("=" * 80)

            hist = run_one_scale(
                args=args,
                nodes=nodes,
                tokenizer=tokenizer,
                train_loaders=train_loaders,
                val_loaders=val_loaders,
                train_sizes=train_sizes,
                participants=participants,
                seed=seed,
            )
            all_histories.append(hist)

            out_name = f"metrics_nodescaling_{args.mode}_k{len(participants)}_seed{seed}.json"
            with open(out_dir / out_name, "w", encoding="utf-8") as f:
                json.dump(hist, f, indent=2)

            final = hist["rounds"][-1]["summary"]
            print(
                f"[FINAL] k={len(participants)} seed={seed} "
                f"mean_all={final['mean_acc_all_nodes']:.3f} "
                f"worst={final['worst_acc_all_nodes']:.3f} "
                f"seen={final['mean_acc_seen_nodes']:.3f} "
                f"heldout={final['mean_acc_heldout_nodes']}"
            )

    summary_df, final_df = flatten_histories(all_histories)
    summary_df.to_csv(out_dir / f"node_scaling_rounds_{args.mode}.csv", index=False)
    final_df.to_csv(out_dir / f"node_scaling_final_per_language_{args.mode}.csv", index=False)

    plot_node_scaling(summary_df, final_df, out_dir)

    print("\nSaved node-scaling outputs in:")
    print(f"  {out_dir}")
    print("Key figures:")
    print(" - fig5_node_scaling_mean_accuracy.png")
    print(" - fig6_node_scaling_worst_accuracy.png")
    print(" - fig7_seen_vs_heldout_accuracy.png")


if __name__ == "__main__":
    main()
