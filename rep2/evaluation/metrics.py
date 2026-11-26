"""Contains Metrics needed for different evals"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from ..models.base import ForwardResult


def next_token_acc(result : ForwardResult, start=1):
    """ out of the seq-start tokens what % were correctly (greedy) predicted? """
    pred = result.logits[0, start-1:-1].argmax(-1) # only need highest
    targets = result.input_ids[0, start:]
    return float((pred == targets).float().mean())


""" split mean logprob and perplexioty in 2 functions (logprob needed for benchmarks.py) """
def mean_logprob(result : ForwardResult, start=1):
    logp = F.log_softmax(result.logits[0, start - 1:-1].float(), dim=-1) # (n-start, vocab)
    targets = result.input_ids[0, start:] # (n-start)
    return float(logp.gather(1, targets[:, None]).mean()) # (n-start,1).mean() = float


def perplexity(result : ForwardResult, start=1):
    return float(np.exp(-mean_logprob(result, start)))

def iou_score(p, q):
    """NOT the same as the paper, as for perf changed to do scoring of all heads at once, but sum() would thus score them the same, need sum(-1,-2)"""
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-12, 1.0)
    q = np.clip(np.asarray(q, dtype=np.float64), 1e-12, 1.0)
    return np.minimum(p, q).sum((-1, -2)) / np.maximum(p, q).sum((-1, -2))
