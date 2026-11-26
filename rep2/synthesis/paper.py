"""SUPERSEDED, the whole file: use refinement.py + prompts.A4 (python -m rep2.run generate with its defaults is the same
method, Refinement with rounds=1). Kept only as the code that made the run out/libraries/full (its
candidates are named initial / refined); don't use it for new runs.

"""
import argparse
from pathlib import Path

import numpy as np

from ..evaluation.evidence import evidence
from ..tasks import TASKS
from ..tasks.task import select_heads
from .llm import LLM
from ..tasks.tinystories import load_tinystories
from . import Method, Synthesizer, run
from .prompts import inital, refine
from .views import format_head_examples, represent_comparison

OUT = Path(__file__).resolve().parent.parent / "out" / "libraries"
N_SCORE = 12    
N_FEEDBACK = 3
N_PROBES = 3     


class Paper(Method):

    def __init__(self, synth, corpus, held_out):
        self.synth = synth
        self.corpus = corpus
        self.scoring = corpus[:N_SCORE]
        self.held_out = held_out
        self.probes = [d["sentence"] for d in corpus[:N_PROBES]]

    def __call__(self, layer, head):
        examples = format_head_examples(self.corpus, layer, head)
        initial, error, cost = self.synth.generate(inital(examples, layer, head, self.synth.helpers, self.synth.model), self.probes)
        if initial is None:
            return {"status": "failed", "error": error, "cost": cost}

        entry = {}
        candidates = {"initial": initial}
        feedback = self.feedback(self.synth.score(initial, layer, head, self.scoring), layer, head)
        if feedback:
            refined, error, c = self.synth.generate(refine(initial, feedback, layer, head, self.synth.helpers, self.synth.model), self.probes)
            cost += c
            if refined is not None:
                candidates["refined"] = refined
            else:
                entry["refine_error"] = error

        scoring = {k: self.synth.score(c, layer, head, self.scoring)["mean_iou"] for k, c in candidates.items()}
        held_out = {k: self.synth.score(c, layer, head, self.held_out)["mean_iou"] for k, c in candidates.items()}
        chosen = max(held_out, key=held_out.get)
        return {**entry, "status": "ok", "programs": candidates, "chosen": chosen, "iou": held_out[chosen],
                "scoring_iou": scoring, "held_out_iou": held_out, "cost": cost}

    """adapted from paper"""
    def feedback(self, score, layer, head):
        """best-n then worst-n, as (iou, comparison_repr)."""
        ok = [s for s in score["per_sentence"] if s["success"] and s["pred"] is not None]
        if not ok:
            return []
        n = N_FEEDBACK
        chosen = ok[:n] + ok[-n:] if len(ok) > 2 * n else ok
        by_sentence = {d["sentence"]: d for d in self.scoring}
        out = []
        for s in chosen:
            d = by_sentence[s["sentence"]]
            out.append((s["iou"], represent_comparison(
                d["tokens"], d["attention"][layer, head].astype(np.float64), s["pred"], s["sentence"])))
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--heads", default="all", help="'all' or 'L,H L,H ...'")
    ap.add_argument("--llm", default="claude-haiku-5-5")
    ap.add_argument("--model-id", default="gpt2")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()

    run_dir = OUT / a.run
    stories = load_tinystories(1000)
    # [500:700] synthesis corpus, [700:750] held-out D_val; whole stories, no truncation (§2.1)
    task = TASKS["tinystories_gpt2"]  # same stories as its synthesis_data
    heads = select_heads(task, a.heads)
    corpus, held_out = evidence(task, stories[500:700], heads), evidence(task, stories[700:750], heads)
    method = Paper(Synthesizer(a.model_id, LLM(a.llm, cache_dir=run_dir / "llm_cache")), corpus, held_out)
    run(run_dir, heads, method, a.workers)


if __name__ == "__main__":
    main()
