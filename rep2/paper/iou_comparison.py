"""The IoU comparison of paper v3. Code from paper seems to be: code/port_old_plots.py
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd

from ..replacement import baselines
from ..models.base import SEED
from ..evaluation.metrics import iou_score
from ..replacement.patterns import ProgramLibrary, intended_programs, real_attention

CONDITIONS = ("random_token", "true_random", "lower_diagonal", "intended", "best")  # Figure 3


def compare(model_id: str, library: ProgramLibrary, best_fits: dict, stories: Sequence[str], seed: int = SEED) -> pd.DataFrame:
    """ layer, head , mean IoU for each condition"""
    rng = np.random.default_rng(seed)
    intended = intended_programs(library)
    scores: dict = {}  
    for story in stories:
        attention = real_attention(model_id, story, max_tokens=None)  # [layers, heads, n, n]
        n = attention.shape[-1]
        for layer in range(attention.shape[0]):
            for head in range(attention.shape[1]):
                a = attention[layer, head]
                patterns = { # get matrices for all the conditions
                    "random_token": baselines.random_token(n, rng),
                    "true_random": baselines.true_random(n, rng),
                    "lower_diagonal": baselines.lower_diagonal(n),
                    "intended": library.run(intended[(layer, head)], story),
                    "best": library.run(best_fits[(layer, head)], story),
                }
                for condition, p in patterns.items():
                    if p is not None and p.shape == (n, n):
                        # put new score keyed on head and condition. couldve use defaultdict
                        key = ((layer, head), condition)
                        if key not in scores:        
                            scores[key] = [] 
                        scores[key].append(float(iou_score(a, p)))
    heads = sorted({h for h, _ in scores})
    rows = []
    for layer, head in heads:
        row = {"layer": layer, "head": head}
        for c in CONDITIONS:
            values = scores.get(((layer, head), c), [])
            row[c] = float(np.mean(values)) if values else float("nan")
            row[f"n_{c}"] = len(values)
        rows.append(row)
    return pd.DataFrame(rows)
