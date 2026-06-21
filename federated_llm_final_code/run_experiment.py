"""
Main federated training loop.

Examples:

Real-data GPU/CPU run:
    python run_experiment.py --mode fedavg --rounds 8 --local-epochs 1 --n-train 500 --n-val 150 --seed 0
    python run_experiment.py --mode qffl   --rounds 8 --local-epochs 1 --n-train 500 --n-val 150 --seed 0 --q 2.0

Smoke test:
    python run_experiment.py --mode fedavg --rounds 2 --n-train 60 --n-val 20 --allow-synthetic-fallback
"""
from __future__ import annotations

import argparse
import json
import os
import random
from typing import Dict, List

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, Dataset

from aggregate import fedavg, qffl
from data import load_all_nodes
from model import (
    build_global_model,
    count_total_params,
    count_trainable_params,
    get_trainable_weights,
    load_tokenizer,
    set_trainable_weights,
)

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
            batch = {k: v.to(DEVICE) for k, v in batch.items()}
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
        batch = {k: v.to(DEVICE) for k, v in batch.items()}
        out = model(**batch)
        losses.append(float(out.loss.detach().cpu()))
        preds.extend(out.logits.argmax(dim=-1).cpu().tolist())
        labels.extend(batch["labels"].cpu().tolist())

    if not labels:
        return 0.0, 0.0, 0.0

    acc = accuracy_score(labels, preds)
    macro_f1 = f1_score(labels, preds, average="macro", zero_division=0)
    avg_loss = sum(losses) / max(len(losses), 1)
    return float(acc), float(macro_f1), float(avg_loss)


def bytes_for_weights(weights: Dict[str, torch.Tensor]) -> int:
    return int(sum(w.numel() * w.element_size() for w in weights.values()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["fedavg", "qffl"], required=True)
    ap.add_argument("--rounds", type=int, default=8)
    ap.add_argument("--local-epochs", type=int, default=1)
    ap.add_argument("--q", type=float, default=2.0)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--n-train", type=int, default=500)
    ap.add_argument("--n-val", type=int, default=150)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--allow-synthetic-fallback", action="store_true")
    ap.add_argument("--fp16", action="store_true", help="Use mixed precision on CUDA.")
    args = ap.parse_args()

    set_seed(args.seed)
    os.makedirs("results", exist_ok=True)

    print(f"[device] {DEVICE}")
    if DEVICE.type == "cuda":
        print(f"[device] {torch.cuda.get_device_name(0)}")
        print(f"[device] CUDA runtime: {torch.version.cuda}")

    tokenizer = load_tokenizer()
    nodes = load_all_nodes(
        n_train=args.n_train,
        n_val=args.n_val,
        seed=args.seed,
        allow_synthetic_fallback=args.allow_synthetic_fallback,
    )

    train_loaders, val_loaders, sizes = [], [], []
    for node in nodes:
        train_ds = TextDataset(node.train_texts, node.train_labels, tokenizer)
        val_ds = TextDataset(node.val_texts, node.val_labels, tokenizer)
        train_loaders.append(DataLoader(train_ds, batch_size=args.batch_size, shuffle=True))
        val_loaders.append(DataLoader(val_ds, batch_size=args.batch_size, shuffle=False))
        sizes.append(len(train_ds))

    global_model = build_global_model()
    global_weights = get_trainable_weights(global_model)

    trainable_params = count_trainable_params(global_model)
    total_params = count_total_params(global_model)
    adapter_bytes = bytes_for_weights(global_weights)
    full_model_bytes = total_params * 4  # FP32 estimate

    print(f"[model] total params: {total_params:,}")
    print(f"[model] trainable/LoRA+head params: {trainable_params:,}")
    print(f"[comm] update payload per client: {adapter_bytes/1e6:.2f} MB")
    print(f"[comm] full model FP32 estimate: {full_model_bytes/1e6:.2f} MB")

    history = {
        "mode": args.mode,
        "args": vars(args),
        "device": str(DEVICE),
        "nodes": [
            {
                "name": n.name,
                "resource": n.resource,
                "source": n.source,
                "train_size": len(n.train_texts),
                "val_size": len(n.val_texts),
                "is_synthetic": n.is_synthetic,
            }
            for n in nodes
        ],
        "model": {
            "total_params": total_params,
            "trainable_params": trainable_params,
            "adapter_bytes_per_client": adapter_bytes,
            "full_model_bytes_per_client_fp32": full_model_bytes,
        },
        "rounds": [],
    }

    for r in range(1, args.rounds + 1):
        client_weights: List[Dict[str, torch.Tensor]] = []
        client_train_losses: List[float] = []

        for i, node in enumerate(nodes):
            client_model = build_global_model()
            set_trainable_weights(client_model, global_weights)

            train_loss = local_train(
                client_model,
                train_loaders[i],
                epochs=args.local_epochs,
                fp16=args.fp16,
            )

            client_weights.append(get_trainable_weights(client_model))
            client_train_losses.append(train_loss)

            # Free VRAM between clients
            del client_model
            if DEVICE.type == "cuda":
                torch.cuda.empty_cache()

        if args.mode == "fedavg":
            global_weights = fedavg(client_weights, sizes)
            agg_weights_used = [s / sum(sizes) for s in sizes]
        else:
            global_weights, agg_weights_used = qffl(
                client_weights, sizes, client_train_losses, q=args.q
            )

        eval_model = build_global_model()
        set_trainable_weights(eval_model, global_weights)

        round_record = {"round": r, "per_node": [], "aggregation_weights": agg_weights_used}

        accs, f1s = [], []
        for i, node in enumerate(nodes):
            acc, macro_f1, val_loss = evaluate(eval_model, val_loaders[i])
            accs.append(acc)
            f1s.append(macro_f1)

            round_record["per_node"].append({
                "node": node.name,
                "resource": node.resource,
                "val_acc": acc,
                "macro_f1": macro_f1,
                "val_loss": val_loss,
                "train_loss": client_train_losses[i],
                "agg_weight": agg_weights_used[i],
                "is_synthetic": node.is_synthetic,
            })

            print(
                f"[{args.mode} round {r:02d}] {node.name:9s} "
                f"acc={acc:.3f} f1={macro_f1:.3f} "
                f"train_loss={client_train_losses[i]:.3f} "
                f"agg={agg_weights_used[i]:.3f}"
            )

        round_record["summary"] = {
            "mean_acc": float(np.mean(accs)),
            "worst_acc": float(np.min(accs)),
            "fairness_gap": float(np.max(accs) - np.min(accs)),
            "mean_macro_f1": float(np.mean(f1s)),
            "worst_macro_f1": float(np.min(f1s)),
        }

        print(
            f"[{args.mode} round {r:02d} summary] "
            f"mean_acc={round_record['summary']['mean_acc']:.3f} "
            f"worst_acc={round_record['summary']['worst_acc']:.3f} "
            f"gap={round_record['summary']['fairness_gap']:.3f}"
        )

        history["rounds"].append(round_record)

        del eval_model
        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()

    out_path = f"results/metrics_{args.mode}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    print(f"\nSaved results to {out_path}")


if __name__ == "__main__":
    main()
