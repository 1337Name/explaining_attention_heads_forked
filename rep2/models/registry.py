"""Model registry with factories to create hookable models from registry entries. 

Can use TL models (check if its verified and basic works using the run_checks)
Can use Model with own attn implementation like the paper authors done it. Provide the install function!
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Callable

import torch

from . import gpt2_attention
from .base import AttentionBackend

DEVICE_ENV = "REP2_DEVICE"  # auto | cuda | cpu: overrides every model's device, e.g. REP2_DEVICE=cpu for a test


@dataclass(frozen=True)
class ModelRecipe:
    model_id: str  # HF id
    name: str 
    token_description: str  # how prompts call tokens
    space_marker: str  # what tokenizer puts in front of a token that starts a new word
    install: Callable | None = None  
    dtype: torch.dtype = torch.float32
    device: str = "auto"  # "auto": GPU if there is one, else CPU | "cuda": GPU or fail | "cpu"


REGISTRY: dict[str, ModelRecipe] = {r.model_id: r for r in (
    ModelRecipe("gpt2", "GPT2-small", "GPT2 BPE", "Ġ", install=gpt2_attention.install),
    ModelRecipe("unsloth/gemma-3-1b-pt", "Gemma-3-1B", "Gemma SentencePiece", "▁"),
    ModelRecipe("huggyllama/llama-7b", "LLaMA-7B", "LLaMA SentencePiece", "▁", dtype=torch.float16,
                device="cuda"),  # fp16: our GPUs are V100s (no bf16); 7B on a CPU would run for hours: fail instead
)}


def device(recipe: ModelRecipe) -> str:
    wanted = os.environ.get(DEVICE_ENV, recipe.device)
    if wanted == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if wanted.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(f"{recipe.model_id} is set to run on {wanted!r}, but torch sees no GPU. ")
    return wanted


def make_hf_backend(model_id: str) -> AttentionBackend:
    from .hf_paper_backend import HFPatchBackend

    recipe = REGISTRY[model_id]
    return HFPatchBackend(recipe.model_id, recipe.install, dtype=recipe.dtype, device=device(recipe))


def make_tl_backend(model_id: str) -> AttentionBackend:
    from .tl_backend import TLBackend

    recipe = REGISTRY[model_id]
    where = device(recipe)
    print(f"[model] {recipe.model_id} on {where}, {recipe.dtype}", flush=True)  # shows up in Slurm logs
    return TLBackend(recipe.model_id, dtype=recipe.dtype, device=where)
