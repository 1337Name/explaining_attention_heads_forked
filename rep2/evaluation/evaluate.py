"""Evaluate head replacements on a task: for each source, replace each role's heads and the whole circuit, and measure.

  python -m rep2.run evaluate <task> <source>... [--also <task>...]
  e.g.  python -m rep2.run evaluate ioi_gpt2 unmodified zero first_token lower_diagonal paper_best_fit \
            full_best_fit ioi_r6 ioi_contrast_r6 --also tinystories_gpt2

Sources:
  unmodified           no replacement (one row)
  zero                 the heads' output set to 0
  <baseline>           a pattern from replacement/baselines.py: first_token, lower_diagonal, true_random, random_token
  paper                the paper's programs (data/gpt2_programs.py), each head its own
  <run>                programs of out/libraries/<run>, each head its own
  <library>_best_fit   the best-fitting program per head, from out/reproduction/<library>/best_fits.csv
                       (run.py paper select): how the paper picks programs
Writes out/evaluation/<task>/<source>.csv: one row per role of the task's circuit and one for the whole circuit,
with the task's measure (test data). The circuit row also has each --also task's measure for the same replacement,
and the median IoU over the circuit heads on the first N_IOU test texts of each task. Programs run first, once and in
parallel (patterns.py; stored, so a restart skips them), then only forward passes. A source whose csv already exists
is skipped (an interrupted call just continues; delete the csv to recompute). Every call is appended to
out/evaluation/<task>/runs.jsonl (arguments, date, git commit)."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from ..models.registry import make_tl_backend
from ..report.provenance import log_run
from ..tasks import TASKS
from .evidence import N_IOU, evidence
from .metrics import iou_score
from .patterns import prepare
from .storage import write_atomic

OUT = Path(__file__).resolve().parent.parent / "out"


def iou_median(source, heads, data):
    """median over heads of each head's mean IoU with the real attention on data (from evidence)"""
    per_head = []
    for h in heads:
        values = []
        for d in data:
            m = source(h, d["sentence"])
            ok = m is not None and np.shape(m) == d["attention"][h].shape
            values.append(iou_score(d["attention"][h].astype(float), m) if ok else 0.0)
        per_head.append(np.mean(values))
    return float(np.median(per_head))


def evaluate(backend, task, measures, source_name, replacer, patterns, also=()):
    """rows for one source on one task, see the module docstring. measures: {task name: task.measure(backend)},
    built once because a measure computes the unmodified model's numbers when it is made. replacer, patterns: from
    patterns.prepare."""
    nodes = task.circuit()
    groups = {}
    for n in nodes:
        groups.setdefault(n.role, []).append((n.layer, n.head))
    groups["circuit"] = list(dict.fromkeys((n.layer, n.head) for n in nodes))
    if source_name == "unmodified":
        groups = {"circuit": []}

    rows = []
    for group, heads in groups.items():
        row = {"source": source_name, "group": group, "heads": len(heads), **measures[task.name](replacer, heads)}
        if group == "circuit":
            for other in also:
                row |= {f"{other.name} {k}": v for k, v in measures[other.name](replacer, heads).items()}
            if patterns is not None:
                for t in (task, *also):
                    row[f"iou {t.name}"] = iou_median(patterns, heads, evidence(t, t.test_texts()[:N_IOU], heads, backend))
        rows.append(row)
        print(row, flush=True)
    return pd.DataFrame(rows)


def cli(argv):
    ap = argparse.ArgumentParser(prog="python -m rep2.run evaluate")
    ap.add_argument("task", choices=sorted(TASKS))
    ap.add_argument("sources", nargs="+")
    ap.add_argument("--also", nargs="*", default=[], choices=sorted(TASKS))
    ap.add_argument("--workers", type=int, default=None, help="processes for running programs (default: as many as CPUs and free RAM allow)")
    a = ap.parse_args(argv)

    task, also = TASKS[a.task], [TASKS[t] for t in a.also]
    if any(t.model_id != task.model_id for t in also):
        ap.error("--also tasks must be on the same model as the task")
    out = OUT / "evaluation" / task.name
    log_run(out, {"command": "evaluate", "argv": argv})
    # a source whose csv exists is done (e.g. before the job was interrupted): delete the csv to compute it again
    todo = [name for name in a.sources if not (out / f"{name}.csv").exists()]
    if len(todo) < len(a.sources):
        print(f"[evaluate] already done, skipped: {[n for n in a.sources if n not in todo]}", flush=True)
    if not todo:
        return
    sources = prepare(task, todo, also, a.workers)  # phase 1, CPU: every program runs once, in parallel
    backend = make_tl_backend(task.model_id)  # phase 2: only forward passes
    measures = {t.name: t.measure(backend) for t in (task, *also)}
    for name, (replacer, patterns) in sources.items():
        rows = evaluate(backend, task, measures, name, replacer, patterns, also)
        write_atomic(out / f"{name}.csv", rows.to_csv(index=False).encode())
