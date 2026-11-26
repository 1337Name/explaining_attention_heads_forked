"""replace heads in order and measure"""
from __future__ import annotations

import logging
from typing import Sequence

import pandas as pd

from ..models.base import Head
from .measures import Measure
from ..replacement.replacers import Replacer

log = logging.getLogger(__name__)


def run_sweep(
    heads: Sequence[Head],   # head in replacement order
    replacer: Replacer,      # programs, pruning, a baseline pattern, whatever
    measure: Measure,
    ks: Sequence[int],       # "step size" for replacing (e.g. we might wanan replace first ones one by one, then increasse step size -> just give sequence)
) -> pd.DataFrame:
    rows = []
    for i, k in enumerate(ks, 1):
        rows.append({"k": k, **measure(replacer, heads[:k])})
        if len(ks) <= 20 or i % 10 == 0:
            log.info("sweep: %d/%d heads replaced, %s", k, len(heads), _short(rows[-1])) #claud emagic
    return pd.DataFrame(rows)


def _short(row):
    return ", ".join(f"{name} {value:.3g}" for name, value in row.items() if name != "k")
