"""
Real African-language sentiment data loader for the federated POC.

Default dataset:
    HausaNLP/AfriSenti-Twitter

Why this dataset?
    AfriSenti contains 110k+ annotated tweets across 14 under-represented African
    languages. For the paper, each language is treated as a separate federated node.

Important:
    AfriSenti uses a Hugging Face dataset loading script. Use datasets==3.6.0 and
    trust_remote_code=True. Newer datasets>=4.0 removed dataset-script support.
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

LABELS = ["negative", "neutral", "positive"]
LABEL2ID = {name: i for i, name in enumerate(LABELS)}

# Five real African language nodes.
# resource controls local TRAINING data size only. Validation is kept more even
# so that low-resource performance can be measured more reliably.
DATASET_SPECS: Dict[str, Dict[str, object]] = {
    "Swahili":   {"hf_dataset": "HausaNLP/AfriSenti-Twitter", "hf_config": "swa", "resource": "high"},
    "Hausa":     {"hf_dataset": "HausaNLP/AfriSenti-Twitter", "hf_config": "hau", "resource": "high"},
    "Yoruba":    {"hf_dataset": "HausaNLP/AfriSenti-Twitter", "hf_config": "yor", "resource": "medium"},
    "Igbo":      {"hf_dataset": "HausaNLP/AfriSenti-Twitter", "hf_config": "ibo", "resource": "medium"},
    "XiTsonga":  {"hf_dataset": "HausaNLP/AfriSenti-Twitter", "hf_config": "tso", "resource": "low"},
}

RESOURCE_MULTIPLIER = {"high": 1.0, "medium": 0.25, "low": 0.05}


_SYN_TEMPLATES = {
    "negative": [
        "this is bad {w}", "i hate {w}", "{w} was terrible",
        "very poor {w} experience", "{w} disappointed everyone",
        "nothing good about {w}", "{w} broke again",
    ],
    "neutral": [
        "{w} happened today", "this is {w}", "i saw {w} earlier",
        "{w} is normal", "{w} continues as usual", "no change in {w}",
    ],
    "positive": [
        "this is great {w}", "i love {w}", "{w} was wonderful",
        "excellent {w} experience", "{w} exceeded expectations",
        "{w} works perfectly", "highly recommend this {w}",
    ],
}
_SYN_WORDS = [
    "service", "food", "weather", "meeting", "product", "school", "market",
    "clinic", "bus", "election", "harvest", "festival", "exam", "water",
    "electricity", "internet",
]


@dataclass
class NodeData:
    name: str
    train_texts: List[str]
    train_labels: List[int]
    val_texts: List[str]
    val_labels: List[int]
    source: str
    resource: str
    is_synthetic: bool


def _normalize_label(x) -> Optional[int]:
    if isinstance(x, str):
        s = x.strip().lower()
        if s in LABEL2ID:
            return LABEL2ID[s]
        if s in {"neg", "negative_label"}:
            return LABEL2ID["negative"]
        if s in {"neu", "neutral_label"}:
            return LABEL2ID["neutral"]
        if s in {"pos", "positive_label"}:
            return LABEL2ID["positive"]
        try:
            return int(s) % 3
        except Exception:
            return None

    try:
        return int(x) % 3
    except Exception:
        return None


def _find_column(columns, candidates):
    lower = {c.lower(): c for c in columns}
    for cand in candidates:
        if cand.lower() in lower:
            return lower[cand.lower()]
    return None


def _extract_text_and_labels(ds) -> Tuple[List[str], List[int]]:
    text_col = _find_column(ds.column_names, ["tweet", "text", "sentence", "content"])
    label_col = _find_column(ds.column_names, ["label", "labels", "sentiment"])

    if text_col is None or label_col is None:
        raise ValueError(f"Could not find text/label columns. Columns: {ds.column_names}")

    texts, labels = [], []
    for row in ds:
        text = row[text_col]
        label = _normalize_label(row[label_col])
        if text is None or label is None:
            continue
        text = str(text).strip()
        if not text:
            continue
        texts.append(text)
        labels.append(label)

    if not texts:
        raise ValueError("Dataset loaded but no usable text/label rows were found.")
    return texts, labels


def _load_hf_dataset(dataset_name: str, config: Optional[str], seed: int) -> Tuple[List[str], List[int], str]:
    from datasets import load_dataset

    kwargs = {"trust_remote_code": True}

    try:
        ds = (
            load_dataset(dataset_name, config, split="train", **kwargs)
            if config
            else load_dataset(dataset_name, split="train", **kwargs)
        )
    except Exception:
        dsdict = (
            load_dataset(dataset_name, config, **kwargs)
            if config
            else load_dataset(dataset_name, **kwargs)
        )
        first_split = next(iter(dsdict.keys()))
        ds = dsdict[first_split]

    ds = ds.shuffle(seed=seed)
    texts, labels = _extract_text_and_labels(ds)
    return texts, labels, f"{dataset_name}/{config or 'default'}"


def _make_synthetic(n_samples: int, seed: int) -> Tuple[List[str], List[int]]:
    rng = random.Random(seed)
    texts, labels = [], []
    for _ in range(n_samples):
        label_name = rng.choice(LABELS)
        template = rng.choice(_SYN_TEMPLATES[label_name])
        texts.append(template.format(w=rng.choice(_SYN_WORDS)))
        labels.append(LABEL2ID[label_name])
    return texts, labels


def _balanced_subsample(texts, labels, n_total, seed):
    """Simple deterministic shuffle/slice. Keeps code robust even if classes are imbalanced."""
    rng = random.Random(seed)
    idx = list(range(len(texts)))
    rng.shuffle(idx)
    idx = idx[: min(n_total, len(idx))]
    return [texts[i] for i in idx], [labels[i] for i in idx]


def load_all_nodes(
    n_train: int = 800,
    n_val: int = 200,
    seed: int = 0,
    allow_synthetic_fallback: bool = False,
) -> List[NodeData]:
    nodes: List[NodeData] = []

    for i, (node_name, spec) in enumerate(DATASET_SPECS.items()):
        resource = str(spec["resource"])
        train_target = max(10, int(n_train * RESOURCE_MULTIPLIER[resource]))
        val_target = max(20, int(n_val))

        try:
            texts, labels, source = _load_hf_dataset(
                str(spec["hf_dataset"]),
                str(spec["hf_config"]) if spec.get("hf_config") else None,
                seed + i,
            )
            is_synthetic = False
        except Exception as e:
            if not allow_synthetic_fallback:
                raise RuntimeError(
                    f"Could not load real data for node '{node_name}'. Reason: {e}\n"
                    "Fix the dataset install/config, or rerun with --allow-synthetic-fallback "
                    "for a smoke test only."
                ) from e
            total_needed = train_target + val_target
            texts, labels = _make_synthetic(total_needed, seed=seed + i)
            source = "synthetic-fallback"
            is_synthetic = True

        total_target = train_target + val_target
        texts, labels = _balanced_subsample(texts, labels, total_target, seed + 100 + i)

        train_texts = texts[:train_target]
        train_labels = labels[:train_target]
        val_texts = texts[train_target:train_target + val_target]
        val_labels = labels[train_target:train_target + val_target]

        if not val_texts:
            # last-resort fallback, should rarely happen
            val_texts = train_texts[-min(20, len(train_texts)):]
            val_labels = train_labels[-min(20, len(train_labels)):]

        nodes.append(NodeData(
            name=node_name,
            train_texts=train_texts,
            train_labels=train_labels,
            val_texts=val_texts,
            val_labels=val_labels,
            source=source,
            resource=resource,
            is_synthetic=is_synthetic,
        ))

        print(
            f"[data] {node_name:9s} | {resource:6s} | "
            f"{len(train_texts):4d} train / {len(val_texts):4d} val | "
            f"{'SYNTHETIC' if is_synthetic else 'REAL'} | {source}"
        )

    return nodes


if __name__ == "__main__":
    load_all_nodes(n_train=100, n_val=30, seed=0, allow_synthetic_fallback=True)
