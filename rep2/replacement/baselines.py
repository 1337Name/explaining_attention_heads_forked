"""
right now limited to paperr but would be interesting to make others 
because true_random and lower_diagonal its really the same thing just one is random and the other is the mean 
"""
from __future__ import annotations

import numpy as np


def random_token(n, rng):
    """put all attention on one random token"""
    m = np.zeros((n, n))
    rows = np.arange(n)
    m[rows, rng.integers(0, rows + 1)] = 1.0
    return m


def true_random(n, rng):
    """random weights over every position a row can see, taken from random_causal_softmax in notebookv v2."""
    logits = rng.standard_normal((n, n))
    mask = np.triu(np.ones((n, n), dtype=bool), k=1)
    logits[mask] = -1e9
    logits = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(logits)
    return e / e.sum(axis=1, keepdims=True)


def lower_diagonal(n, rng=None):
    """equal weight on every position below diagonal"""
    m = np.tril(np.ones((n, n)))
    return m / m.sum(axis=1, keepdims=True)

def first_token(n, rng=None):
    """ all attention on pos 0 """
    m = np.zeros((n, n))
    m[:, 0] = 1.0
    return m
    