"""Best fit selection

Comparison with IOU to the real attention matrix, select the best fit (average over dataest)

An important point that the paper discards matrices over 64 dimension in the comparison, so to safe compute we can also just skip those sentences
For a better eval migh consider removing it but for reproducing ig make it like this

this is actually a bug claude found in the notebook: 

# cell 11, line 17: real attention is computed on at most 64 tokens
enc = tok(sent, return_tensors="pt", truncation=True, max_length=64).to(device)
...
# cell 11, line 26: a program's matrix must have the same shape, otherwise the pair is skipped
if pmat.shape != a[hi].shape:
    continue
"""
from __future__ import annotations

import logging
from typing import Sequence

import numpy as np
import pandas as pd

from ..models.base import load_tokenizer, reference_model
from ..evaluation.metrics import iou_score
from ..replacement.patterns import ProgramLibrary, real_attention

log = logging.getLogger(__name__)


def select_best_programs(
    model_id: str, library: ProgramLibrary, stories: Sequence[str], max_tokens: int | None = 64
) -> pd.DataFrame:
    """Selects best program for each head and returns them sorted by iou (replacement-order already) """
    names = list(library.programs)
    tokenizer = load_tokenizer(model_id)
    config = reference_model(model_id).config
    totals = np.zeros((config.num_hidden_layers, config.num_attention_heads, len(names)))  # sum of IoUs
    counts = np.zeros_like(totals)  # how many stories each (layer, head, program) was scored on
    for i, story in enumerate(stories, 1):
        if i % 100 == 0:
            log.info("selection: %d/%d stories", i, len(stories))
        if max_tokens is not None and len(tokenizer(story)["input_ids"]) > max_tokens:
            continue  # see docstring, its what the paper has a bug but for non-reproduction dont use it for paper its 64
        attention = real_attention(model_id, story, max_tokens)  # [layers, heads, n, n]
        n = attention.shape[-1]
        for p, name in enumerate(names):
            mat = library.run(name, story)
            if mat is None or mat.shape != (n, n):
                continue  #  program failed on this story
            totals[:, :, p] += iou_score(attention, mat)  # one program against every head at once
            counts[:, :, p] += 1

    means = np.where(counts > 0, totals / counts, -np.inf) # failure on everything gets -infinity (could think about if a pogram fails even once we do not want it realistically)
    rows = []
    for layer in range(means.shape[0]):
        for head in range(means.shape[1]):
            best = int(np.argmax(means[layer, head]))
            rows.append({"layer": layer, "head": head, "best_program": names[best],
                         "best_iou": float(means[layer, head, best]),
                         "n_stories": int(counts[layer, head, best])})
    return pd.DataFrame(rows).sort_values("best_iou", ascending=False, kind="stable").reset_index(drop=True)
