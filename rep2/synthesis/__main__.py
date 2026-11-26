"""python -m rep2.run generate <run> [--task tinystories_gpt2|ioi_gpt2|ioi_pairs_gpt2] [--prompts a4|contrast]
                                 [--rounds 1] [--patience N] [--heads all|circuit|"5,1 9,9"] [--llm claude-haiku-5-5]
                                 [--workers 8]
-> out/libraries/<run>/L{l}H{h}.py (the chosen program) + log.jsonl (one line per head, every candidate)
   + runs.jsonl (one line per call: all settings, model, date, git commit)
The task gives the model, the data (its synthesis_data) and the circuit. Defaults are the paper's method.
"""
import argparse
from pathlib import Path

from ..evaluation.evidence import evidence
from ..report.provenance import log_run
from ..tasks import TASKS
from ..tasks.task import select_heads
from . import Synthesizer, run
from .contrast import Contrast
from .llm import LLM
from .prompts import A4
from .refinement import Refinement

OUT = Path(__file__).resolve().parent.parent / "out" / "libraries"

PROMPTS = {"a4": A4, "contrast": Contrast}  # a4 (paper appendix4) = prompts.py, contrast = contrast.py


def cli(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--task", default="tinystories_gpt2", choices=sorted(TASKS))
    ap.add_argument("--prompts", default="a4", choices=sorted(PROMPTS))
    ap.add_argument("--rounds", type=int, default=1)
    ap.add_argument("--patience", type=int, default=None)
    ap.add_argument("--heads", default="all", help="'all', 'circuit' (the task's circuit) or 'L,H L,H ...'")
    ap.add_argument("--llm", default="claude-haiku-5-5")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args(argv)

    task = TASKS[a.task]
    run_dir = OUT / a.run
    log_run(run_dir, {"command": "generate", **vars(a), "model_id": task.model_id})  # every call, also resumed ones
    heads = select_heads(task, a.heads)
    texts, held_out_texts = task.synthesis_data()
    # from out/evidence if computed before (e.g. by `run.py evidence` on the cluster): then no model is loaded at all
    data, held_out = evidence(task, texts, heads), evidence(task, held_out_texts, heads)
    synth = Synthesizer(task.model_id, LLM(a.llm, cache_dir=run_dir / "llm_cache"))
    method = Refinement(synth, PROMPTS[a.prompts](synth.helpers, synth.model), data, held_out, a.rounds, a.patience)
    run(run_dir, heads, method, a.workers)


if __name__ == "__main__":
    cli()
