"""
Quick diagnostic: checks whether a node's low accuracy is a labeling bug
(e.g. skewed validation label distribution + model collapsing to one class)
or a genuine representation issue.

Run:
    python diagnose_node.py XiTsonga
"""
import sys
from collections import Counter
from data import load_all_nodes

def main():
    node_name = sys.argv[1] if len(sys.argv) > 1 else "XiTsonga"
    nodes = load_all_nodes(n_train=100, n_val=30, seed=0, allow_synthetic_fallback=True)
    node = next(n for n in nodes if n.name == node_name)

    print(f"\n=== {node_name} ===")
    print(f"source: {node.source} | synthetic: {node.is_synthetic}")
    print(f"train label distribution: {Counter(node.train_labels)}")
    print(f"val label distribution:   {Counter(node.val_labels)}")
    print(f"\nFirst 5 train examples:")
    for t, l in list(zip(node.train_texts, node.train_labels))[:5]:
        print(f"  [{l}] {t[:80]}")
    print(f"\nFirst 5 val examples:")
    for t, l in list(zip(node.val_texts, node.val_labels))[:5]:
        print(f"  [{l}] {t[:80]}")

    # The diagnostic question: if val labels are heavily skewed to one class
    # (e.g. 80% "negative") and accuracy is still below the majority-class
    # baseline, the model is anti-correlated -- worth checking predictions
    # directly (add a --predict flag to run_experiment.py if this looks off).
    val_counts = Counter(node.val_labels)
    majority_frac = max(val_counts.values()) / sum(val_counts.values())
    print(f"\nMajority-class baseline accuracy (always predict most common label): "
          f"{majority_frac:.3f}")
    print("If your reported val_acc is well below this number, the model is "
          "anti-correlated with the true labels -- check label encoding consistency "
          "between train/val and across the AfriSenti config used.")

if __name__ == "__main__":
    main()
