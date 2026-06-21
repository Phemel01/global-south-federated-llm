"""
Base model + LoRA adapter setup.

The POC uses a small multilingual encoder so the experiment can run on an 8 GB
laptop GPU. For a stronger later run, try replacing BASE_MODEL with an
African-language-focused encoder, then update target_modules if needed.
"""
from typing import Dict
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from peft import LoraConfig, get_peft_model

BASE_MODEL = "distilbert-base-multilingual-cased"
NUM_LABELS = 3

LORA_CONFIG = LoraConfig(
    r=8,
    lora_alpha=16,
    lora_dropout=0.05,
    bias="none",
    task_type="SEQ_CLS",
    target_modules=["q_lin", "v_lin"],
    modules_to_save=["classifier", "pre_classifier"],
)


def load_tokenizer():
    return AutoTokenizer.from_pretrained(BASE_MODEL)


def build_global_model():
    base = AutoModelForSequenceClassification.from_pretrained(BASE_MODEL, num_labels=NUM_LABELS)
    model = get_peft_model(base, LORA_CONFIG)
    return model


def get_trainable_weights(model) -> Dict[str, torch.Tensor]:
    return {
        n: p.detach().clone().cpu()
        for n, p in model.named_parameters()
        if p.requires_grad
    }


def set_trainable_weights(model, weights: Dict[str, torch.Tensor]):
    state = model.state_dict()
    with torch.no_grad():
        missing = []
        for name, w in weights.items():
            if name in state:
                state[name].copy_(w.to(state[name].device))
            else:
                missing.append(name)
        if missing:
            raise KeyError(f"Missing {len(missing)} keys. First few: {missing[:5]}")


# Backward-compatible aliases
get_lora_weights = get_trainable_weights
set_lora_weights = set_trainable_weights


def count_trainable_params(model) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def count_total_params(model) -> int:
    return sum(p.numel() for p in model.parameters())
