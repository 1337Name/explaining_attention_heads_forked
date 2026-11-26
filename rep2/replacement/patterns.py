""" Responsible for dealign with programs and producing the attention matrices 
"""

from __future__ import annotations

import importlib.util
import inspect
import re
import zlib
from collections import OrderedDict, Counter
from pathlib import Path
from typing import Mapping, Protocol

import numpy as np
import pandas as pd
import torch

from ..models.base import SEED, Head, load_tokenizer, reference_model





def intended_programs(library: ProgramLibrary) -> dict:
    """the programs for eachg head"""
    out = {}
    for name in library.programs:
        m = re.search(r"_[Ll](\d+)[Hh](\d+)$", name)
        out[(int(m.group(1)), int(m.group(2)))] = name
    return out

def load_best_fits(path: str | Path) -> dict[Head, str]:
    """
    reads csv of best fits and sorts by iou
    returns {(layer, head): best_program} """
    df = pd.read_csv(path).sort_values("best_iou", ascending=False, kind="stable")
    return {(int(r.layer), int(r.head)): str(r.best_program) for r in df.itertuples()}

def random_assignment(library, heads, seed=SEED):
    """each head gets a random program from the library (fixed per head)"""
    rng = np.random.default_rng(seed)
    names = sorted(library.programs)
    return {h: names[rng.integers(len(names))] for h in heads}




def load_programs(path: str | Path) -> dict:
    """in the program file attention program names end in _L<layer>H<head>. Each function is called
    as fn(text, tokenizer) and returns (label, matrix).
    Returns {name : function} for all programs found"""
    spec = importlib.util.spec_from_file_location(Path(path).stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return {
        name: fn
        for name, fn in inspect.getmembers(module, inspect.isfunction)
        if re.search(r"_[Ll]\d+[Hh]\d+$", name)
    }

class ProgramLibrary:
    """ Runs programs on text, caching the results up to max_bytes lru drop.
    cache size need to be one pass or its basically uselesss with lru drop! """
    def __init__(self, programs, tokenizer, max_bytes=4 * 1024**3):
        """programs: {name: fn}, from load_programs (the paper's file) or synthesis.load_run (a generated run)"""
        self.programs = programs
        self.tokenizer = tokenizer
        self.max_bytes = max_bytes
        self._cache = OrderedDict()  # (name, text) -> matrix or None (program failed)
        self._bytes = 0
        self.failures = Counter()   # {program_name: n_crashes}.
        #todo integrate failures into the pipeline (only if needed / see theres errors)

    def run(self, name, text):
        key = (name, text)
        if key in self._cache:
            self._cache.move_to_end(key)  # mark as recently used
            return self._cache[key]

        np.random.seed(SEED)      # some call np.random in the gpt2 programs
        try:
            _, mat = self.programs[name](text, self.tokenizer) # run program
            mat = np.asarray(mat, dtype=np.float64)
        except Exception:
            self.failures[name] += 1
            mat = None
        self._cache[key] = mat
        self._bytes += _nbytes(mat)
        while self._bytes > self.max_bytes:
            _, old = self._cache.popitem(last=False)  # oldest first
            self._bytes -= _nbytes(old)
        return mat


def _nbytes(mat):
    return 0 if mat is None else mat.nbytes


class PatternSource(Protocol):
    """Interface for anything called as source(head, text) that returns attention matrix. 
     Example: ProgramPatterns, or a plain function e.g. attend to pos 0 for testing later (not in paper itself)."""

    def __call__(self, head: Head, text: str) -> np.ndarray | None: ...


class ProgramPatterns(PatternSource):
    """ Use Assignment dict to lookup a head's program name from Head tuple, then get program's matrix from ProgramLibrary"""

    def __init__(self, library: ProgramLibrary, assignment: Mapping[Head, str]) -> None:
        unknown = set(assignment.values()) - set(library.programs)
        if unknown:
            raise ValueError(f"assignment names programs not in the library: {sorted(unknown)[:5]}")
        self._library = library
        self.assignment = dict(assignment)

    def __call__(self, head: Head, text: str) -> np.ndarray | None:
        name = self.assignment.get(head)
        return None if name is None else self._library.run(name, text)


class BaselinePatterns(PatternSource):
    """Every head gets make(n, rng) (lower diagonal, true random, first token, ...).
    The rng is seeded per head, not with one fixed seed else would have otoo high variance"""

    def __init__(self, tokenizer, make, seed=SEED):
        self.tokenizer = tokenizer  
        self.make = make
        self.seed = seed

    def __call__(self, head: Head, text: str) -> np.ndarray:
        n = len(self.tokenizer(text)["input_ids"])
        return self.make(n, np.random.default_rng([self.seed, *head]))


class InductionPatterns(PatternSource):
    """token i attends to the token after the latest earlier occurrence of
    itself; with strict=True only if the token before matches too, if no match: everything on token 0"""
    def __init__(self, tokenizer, strict=True): 
        self.tokenizer = tokenizer
        self.strict = strict
    def __call__(self, head, text):
        ids = self.tokenizer(text)["input_ids"] # need to actually look at the tokens for this
        n = len(ids)
        m = np.zeros((n,n))
        for i in range(n):
            target = 0
            for j in range(i-1,0,-1): # look backwards
                if ids[j-1] == ids[i]:
                    if not self.strict or (j>=2 and ids[j-2] == ids[i-1]): # tokens 1 pos back also need to match if strict
                        target = j # what came after before
                        break
            m[i, target] = 1.0 #either it found or its still 0 from init
        return m
        

class Override(PatternSource):
    """Patterns from source arg for the given heads, from default arg for every other head.
    e.g. Override(ProgramPatterns(library, best_fits), known_heads.INDUCTION, InductionPatterns(tok)):
    the best programs, but the known induction heads get the hand-written induction program."""

    def __init__(self, default, heads, source):
        self.default = default
        self.heads = set(heads)
        self.source = source

    def __call__(self, head, text):
        return (self.source if head in self.heads else self.default)(head, text)


def real_attention(model_id: str, text: str, max_tokens: int | None) -> np.ndarray:
    tokenizer = load_tokenizer(model_id)
    if max_tokens is None:
        enc = tokenizer(text, return_tensors="pt")
    else:
        enc = tokenizer(text, return_tensors="pt", truncation=True, max_length=max_tokens)
    with torch.no_grad():
        attentions = reference_model(model_id)(enc["input_ids"], output_attentions=True).attentions
    return np.stack([a[0].double().numpy() for a in attentions])

class RealAttention(PatternSource):
    """unmodified attention kinda rn mostly useful for visualisation and prrobably pipeline; read through the backend"""
    def __init__(self, backend):
        self.backend = backend
        self._text = None
        self._attention = None  # {head: [n, n]}

    def __call__(self, head, text):
        if text != self._text:  # cache the last text completely, cause might just ask for all 144 heads on it
            self._text, self._attention = text, self.backend.attention(text, self.backend.all_heads())
        return self._attention[head]
