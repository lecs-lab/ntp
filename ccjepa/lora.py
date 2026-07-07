"""Minimal self-contained LoRA (no peft dependency).

Freezes the base model and injects low-rank adapters into the target Linear
layers (default: attention q/v projections). Only the adapters + any modules
created in CCJEPA (control vectors, predictor tokens, adversary) stay trainable.
"""

from __future__ import annotations

import math

import torch.nn as nn


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank=16, alpha=32, dropout=0.0):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.scaling = alpha / rank
        self.lora_A = nn.Linear(base.in_features, rank, bias=False)
        self.lora_B = nn.Linear(rank, base.out_features, bias=False)
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)            # start as identity (B=0)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        return self.base(x) + self.scaling * self.lora_B(self.lora_A(self.drop(x)))


def apply_lora(model, rank=16, alpha=32, targets=("q_proj", "v_proj"),
               dropout=0.0) -> int:
    """Freeze `model` and wrap matching Linear layers with LoRA. Returns count."""
    for p in model.parameters():
        p.requires_grad_(False)
    to_replace = []
    for module in model.modules():
        for child_name, child in module.named_children():
            if isinstance(child, nn.Linear) and any(t in child_name for t in targets):
                to_replace.append((module, child_name, child))
    for parent, child_name, child in to_replace:
        setattr(parent, child_name, LoRALinear(child, rank, alpha, dropout))
    return len(to_replace)
