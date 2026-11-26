"""What replacing heads is: a Replacer takes the heads to replace and a text and returns a
Replacement, i.e. which heads get which pattern and which are zeroed. Backends and sweeps only see
Replacements, so a new kind of replacement (baseline pattern, ...) is a new Replacer here.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Protocol

import numpy as np

from ..models.base import Head
from .patterns import PatternSource


# With those Classes abstracrting everything away its now easy to get program for all heads
def resolve(source: PatternSource, heads: Iterable[Head], text: str) -> dict[Head, np.ndarray]:
    """Resolve all given heads to their attention Matrices"""
    resolved = {}
    for head in heads:
        mat = source(head, text)
        if mat is not None:
            resolved[head] = mat
    return resolved



""" Useful helpers/factories to use the above easily. Might be overengineered but like this its clean
create the replacer = Substitute(PatternSource) or replacer = Prune()
then just call replacer(heads, text) agnostically
"""
@dataclass(frozen=True)
class Replacement:
    """store what to replace with what in one place"""
    patterns: dict = field(default_factory=dict)
    zero_heads: frozenset = frozenset()


class Replacer(Protocol):
    """What happens when replaced"""

    def __call__(self, heads: Iterable[Head], text: str) -> Replacement: ...


class Substitute(Replacer):
    """e.g. Substitute(ProgramPatterns(...)) """

    def __init__(self, source: PatternSource) -> None:
        self.source = source

    def __call__(self, heads: Iterable[Head], text: str) -> Replacement:
        return Replacement(patterns=resolve(self.source, heads, text))


class Prune(Replacer):
    """Prune()"""

    def __call__(self, heads: Iterable[Head], text: str) -> Replacement:
        return Replacement(zero_heads=frozenset(heads))
