"""План экспериментов, зафиксированный до замеров."""

import importlib.metadata as md
from dataclasses import dataclass

ATTN = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "in_proj_qkv",
    "in_proj_z",
    "out_proj",
    "in_proj_a",
    "in_proj_b",
)
MLP = ("gate_proj", "up_proj", "down_proj")
PILOT_N = 768
BATCH = 16
LR = 2e-4


@dataclass(frozen=True)
class Variant:
    rank: int = 16
    alpha: int = 32
    mlp: bool = True
    nf4: bool = False
    negatives: bool = True
    per_example: bool = False


# Каждая строка имеет контроль с одним отличием. У r8 и r16 одинаковое alpha/r.
VARIANTS = {
    "lora16": Variant(),
    "lora8": Variant(rank=8, alpha=16),
    "attn16": Variant(mlp=False),
    "alpha16": Variant(alpha=16),
    "plain16": Variant(negatives=False),
    "example16": Variant(per_example=True),
    "qlora16": Variant(nf4=True),
}


def versions():
    out = {}
    for package in [
        "torch",
        "transformers",
        "accelerate",
        "peft",
        "bitsandbytes",
        "fla-core",
        "triton",
    ]:
        try:
            out[package] = md.version(package)
        except md.PackageNotFoundError:
            pass
    return out
