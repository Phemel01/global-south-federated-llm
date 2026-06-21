"""
Main federated training loop.

Usage:
    python run_experiment.py --mode fedavg --synthetic --rounds 3 --local-epochs 1
    python run_experiment.py --mode qffl    --synthetic --rounds 3 --local-epochs 1 --q 2.0
"""
import argparse
import json
import os
import random
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from sklearn.metrics import accuracy_score

from data import load_all_nodes
from model import build_global_model, load_tokenizer, get_lora_weights, set_lora_weights
from aggregate import fedavg, qffl

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class TextDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len=64):
        enc = tokenizer(texts, truncation=True, padding="max_length", max_length=max_len, return_tensors="pt")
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


def local_train(model, loader, epochs, lr=5e-4):
    model.to(DEVICE)
    model.train()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    last_loss = None
    for _ in range(epochs):
        for batch in loader:
            batch = {k: v.to(DEVICE) for k, v in batch.items()}
            opt.zero_grad()
            out = model(**batch)
            out.loss.backward()
            opt.step()
            last_loss = out.loss.item()
    return last_loss if last_loss is not None else 0.0


@torch.no_grad()
def evaluate(model, loader):
    model.to(DEVICE)
    model.eval()
    preds, labels, losses = [], [], []
    for batch in loader:
        batch = {k: v.to(DEVICE) for k, v in batch.items()}
        out = model(**batch)
        losses.append(out.loss.item())
        preds.extend(out.logits.argmax(dim=-1).cpu().tolist())
        labels.extend(batch["labels"].cpu().tolist())
    acc = accuracy_score(labels, preds) if labels else 0.0
    avg_loss = sum(losses) / max(len(losses), 1)
    return acc, avg_loss


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["fedavg", "qffl"], required=True)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--local-epochs", type=int, default=1)
    ap.add_argument("--q", type=float, default=2.0)
    ap.add_argument("--n-train", type=int, default=100)
    ap.add_argument("--n-val", type=int, default=30)
    ap.add_argument("--allow-synthetic-fallback", action="store_true")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0,
                     help="Controls model init, data shuffling, and HF dataset sampling. "
                          "Use the SAME seed across fedavg/qffl runs for a fair head-to-head "
                          "comparison, or different seeds via run_multiseed.py to check stability.")
    args = ap.parse_args()

    set_seed(args.seed)

    os.makedirs("results", exist_ok=True)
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
        val_loaders.append(DataLoader(val_ds, batch_size=args.batch_size))
        sizes.append(len(train_ds))

    global_model = build_global_model()
    global_weights = get_lora_weights(global_model)

    history = {"mode": args.mode, "nodes": [n.name for n in nodes], "rounds": []}

    for r in range(1, args.rounds + 1):
        client_weights, client_losses_train = [], []
        for i, node in enumerate(nodes):
            client_model = build_global_model()
            set_lora_weights(client_model, global_weights)
            train_loss = local_train(client_model, train_loaders[i], epochs=args.local_epochs)
            client_weights.append(get_lora_weights(client_model))
            client_losses_train.append(train_loss)

        if args.mode == "fedavg":
            global_weights = fedavg(client_weights, sizes)
            agg_weights_used = [s / sum(sizes) for s in sizes]
        else:
            global_weights, agg_weights_used = qffl(client_weights, sizes, client_losses_train, q=args.q)

        # evaluate the new global model on every node's local val set
        eval_model = build_global_model()
        set_lora_weights(eval_model, global_weights)
        round_record = {"round": r, "per_node": [], "aggregation_weights": agg_weights_used}
        for i, node in enumerate(nodes):
            acc, val_loss = evaluate(eval_model, val_loaders[i])
            round_record["per_node"].append({
                "node": node.name, "val_acc": acc, "val_loss": val_loss,
                "train_loss": client_losses_train[i], "is_synthetic": node.is_synthetic,
            })
            print(f"[round {r}] {node.name:12s} acc={acc:.3f} val_loss={val_loss:.3f} "
                  f"agg_weight={agg_weights_used[i]:.3f}")
        history["rounds"].append(round_record)

    out_path = f"results/metrics_{args.mode}.json"
    with open(out_path, "w") as f:
        json.dump(history, f, indent=2)
    print(f"\nSaved results to {out_path}")


if __name__ == "__main__":
    main()
