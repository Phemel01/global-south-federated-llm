"""
Generate paper-ready plots and CSV tables from:
    results/metrics_fedavg.json
    results/metrics_qffl.json
"""
import json
import os

import matplotlib.pyplot as plt
import pandas as pd


def load(mode):
    path = f"results/metrics_{mode}.json"
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found -- run run_experiment.py --mode {mode} first.")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def per_node_rows(data):
    rows = []
    node_meta = {n["name"]: n for n in data.get("nodes", [])}
    for r in data["rounds"]:
        for p in r["per_node"]:
            meta = node_meta.get(p["node"], {})
            rows.append({
                "mode": data["mode"],
                "round": r["round"],
                "node": p["node"],
                "resource": p.get("resource", meta.get("resource", "")),
                "train_size": meta.get("train_size", None),
                "val_size": meta.get("val_size", None),
                "source": meta.get("source", ""),
                "val_acc": p["val_acc"],
                "macro_f1": p["macro_f1"],
                "val_loss": p["val_loss"],
                "train_loss": p["train_loss"],
                "agg_weight": p["agg_weight"],
                "is_synthetic": p["is_synthetic"],
            })
    return rows


def summary_rows(data):
    rows = []
    for r in data["rounds"]:
        row = {"mode": data["mode"], "round": r["round"]}
        row.update(r["summary"])
        rows.append(row)
    return rows


def main():
    os.makedirs("results", exist_ok=True)
    fedavg = load("fedavg")
    qffl = load("qffl")
    all_data = [fedavg, qffl]

    per_node = pd.DataFrame([row for d in all_data for row in per_node_rows(d)])
    summary = pd.DataFrame([row for d in all_data for row in summary_rows(d)])
    per_node.to_csv("results/per_node_metrics.csv", index=False)
    summary.to_csv("results/summary_metrics.csv", index=False)

    # Figure 1: per-language accuracy curves
    plt.figure(figsize=(11, 6))
    for mode, style in [("fedavg", "--"), ("qffl", "-")]:
        sub = per_node[per_node["mode"] == mode]
        for node in sub["node"].unique():
            s = sub[sub["node"] == node]
            label = f"{node} ({'FedAvg' if mode == 'fedavg' else 'q-FFL'})"
            plt.plot(s["round"], s["val_acc"], style, label=label, alpha=0.85)
    plt.xlabel("Communication round")
    plt.ylabel("Validation accuracy")
    plt.title("Per-language accuracy over federated rounds")
    plt.grid(alpha=0.3)
    plt.legend(fontsize=8, ncol=2)
    plt.tight_layout()
    plt.savefig("results/fig1_per_language_accuracy.png", dpi=180)
    plt.close()

    # Figure 2: worst-language accuracy
    plt.figure(figsize=(8, 5))
    for mode, label, style in [("fedavg", "FedAvg", "--"), ("qffl", "q-FFL", "-")]:
        s = summary[summary["mode"] == mode]
        plt.plot(s["round"], s["worst_acc"], style, marker="o", label=label)
    plt.xlabel("Communication round")
    plt.ylabel("Worst-language validation accuracy")
    plt.title("Low-resource protection: worst-language accuracy")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig("results/fig2_worst_language_accuracy.png", dpi=180)
    plt.close()

    # Figure 3: final mean vs worst accuracy
    final_rows = []
    for mode, label in [("fedavg", "FedAvg"), ("qffl", "q-FFL")]:
        s = summary[summary["mode"] == mode].sort_values("round").iloc[-1]
        final_rows.append({"method": label, "metric": "Mean accuracy", "value": s["mean_acc"]})
        final_rows.append({"method": label, "metric": "Worst-language accuracy", "value": s["worst_acc"]})
    final_df = pd.DataFrame(final_rows)

    plt.figure(figsize=(8, 5))
    methods = ["FedAvg", "q-FFL"]
    metrics = ["Mean accuracy", "Worst-language accuracy"]
    x = range(len(methods))
    width = 0.35
    for j, metric in enumerate(metrics):
        vals = [final_df[(final_df["method"] == m) & (final_df["metric"] == metric)]["value"].iloc[0] for m in methods]
        plt.bar([i + (j - 0.5) * width for i in x], vals, width, label=metric)
    plt.xticks(list(x), methods)
    plt.ylabel("Final-round validation accuracy")
    plt.title("Final performance: global average vs low-resource protection")
    plt.ylim(0, 1.0)
    plt.grid(alpha=0.3, axis="y")
    plt.legend()
    plt.tight_layout()
    plt.savefig("results/fig3_final_mean_vs_worst.png", dpi=180)
    plt.close()

    # Figure 4: communication cost estimate
    model_info = fedavg.get("model", {})
    adapter_mb = model_info.get("adapter_bytes_per_client", 0) / 1e6
    full_mb = model_info.get("full_model_bytes_per_client_fp32", 0) / 1e6

    plt.figure(figsize=(7, 5))
    plt.bar(["Full model update\n(FP32 estimate)", "LoRA adapter update\n(this experiment)"], [full_mb, adapter_mb])
    plt.ylabel("Payload per client per round (MB)")
    plt.title("Communication efficiency of parameter-efficient federated tuning")
    plt.grid(alpha=0.3, axis="y")
    plt.tight_layout()
    plt.savefig("results/fig4_communication_cost.png", dpi=180)
    plt.close()

    print("Saved paper figures and CSV tables in results/:")
    for name in [
        "fig1_per_language_accuracy.png",
        "fig2_worst_language_accuracy.png",
        "fig3_final_mean_vs_worst.png",
        "fig4_communication_cost.png",
        "per_node_metrics.csv",
        "summary_metrics.csv",
    ]:
        print(f" - results/{name}")


if __name__ == "__main__":
    main()
