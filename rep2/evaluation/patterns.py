""" Generate patterns before the eval. attention mx on a text can be computed before forward
pass jut need source/sequence.  saved to out/patterns/<task>/<source>_<fingerprint>.pkl


  python -m rep2.run patterns <task> <source>... [--also <task>...] [--workers N]
computes the patterns an evaluate call with the same arguments will need, e.g. locally before copying them over."""
import argparse
import multiprocessing
import os
import pickle
from pathlib import Path

import numpy as np

from ..models.base import load_tokenizer
from ..replacement.patterns import PatternSource
from ..replacement.replacers import Substitute
from .evidence import N_IOU
from .sources import make_source
from .storage import write_atomic

OUT = Path(__file__).resolve().parent.parent / "out" / "patterns"
WORKER_GB = 1.5  # RAM one pool process takes: torch, spaCy and the program library are loaded in each


def default_workers() -> int:
    """as many processes as there are CPUs for this job (respects Slurm's allocation) AND free RAM for"""
    cpus = len(os.sched_getaffinity(0))
    available_kb = next(int(line.split()[1]) for line in open("/proc/meminfo") if line.startswith("MemAvailable"))
    return max(1, min(cpus, int(available_kb / 1024**2 / WORKER_GB) - 1))  # -1: leave room for the main process


class StoredPatterns(PatternSource):
    """patterns from a store"""

    def __init__(self, store, source):
        self.store = store
        self.source = source

    def __call__(self, head, text):
        key = (head, text)
        return self.store[key] if key in self.store else self.source(head, text)


def prepare(task, names, also=(), workers=None):
    """returns {source name: (replacer, pattern source or None)} """
    from ..tasks.task import select_heads

    tokenizer = load_tokenizer(task.model_id)
    heads = select_heads(task, "circuit")
    texts = list(dict.fromkeys(t for tk in (task, *also) for t in tk.measure_texts() + tk.test_texts()[:N_IOU]))
    sources = {}
    for name in names:
        replacer, patterns, fingerprint = make_source(name, task.model_id, tokenizer)
        if fingerprint is not None:
            store = pattern_store(task, name, fingerprint, patterns, heads, texts, workers)
            patterns = StoredPatterns(store, patterns)
            replacer = Substitute(patterns)
        sources[name] = (replacer, patterns)
    return sources


def pattern_store(task, name, fingerprint, patterns, heads, texts, workers=None):
    path = OUT / task.name / f"{name}_{fingerprint}.pkl"
    store = pickle.loads(path.read_bytes()) if path.exists() else {}
    todo = [t for t in texts if any((h, t) not in store for h in heads)]
    if not todo:
        return store
    workers = workers or default_workers()
    print(f"[patterns] {name}: {len(todo)} texts x {len(heads)} heads, {workers} processes", flush=True)
    if workers == 1:
        results = (_run(patterns, heads, t) for t in todo)
    else:  # spawn: fresh processes that build the source themselves
        pool = multiprocessing.get_context("spawn").Pool(workers, _init_worker, (task.name, name, heads))
        results = pool.imap(_run_in_worker, todo, chunksize=max(1, len(todo) // (workers * 4)))
    for text, mats in zip(todo, results):
        store.update({(h, text): m for h, m in zip(heads, mats)})
    if workers > 1:
        pool.close()
        pool.join()
    write_atomic(path, pickle.dumps(store))
    return store


def _run(patterns, heads, text):
    return [None if (m := patterns(h, text)) is None else np.asarray(m, dtype=np.float32) for h in heads]


_WORKER = None  # (patterns, heads) in a pool process


def _init_worker(task_name, name, heads):
    global _WORKER
    from ..tasks import TASKS
    task = TASKS[task_name]
    _, patterns, _ = make_source(name, task.model_id, load_tokenizer(task.model_id))
    _WORKER = (patterns, heads)


def _run_in_worker(text):
    return _run(*_WORKER, text)


def cli(argv):
    from ..tasks import TASKS

    ap = argparse.ArgumentParser(prog="python -m rep2.run patterns")
    ap.add_argument("task", choices=sorted(TASKS))
    ap.add_argument("sources", nargs="+")
    ap.add_argument("--also", nargs="*", default=[], choices=sorted(TASKS))
    ap.add_argument("--workers", type=int, default=None, help="processes (default: as many as CPUs and free RAM allow)")
    a = ap.parse_args(argv)
    prepare(TASKS[a.task], a.sources, [TASKS[t] for t in a.also], a.workers)
