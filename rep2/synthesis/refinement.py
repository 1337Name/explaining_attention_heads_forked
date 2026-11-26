"""Refinement: an initial program, then up to `rounds` refinements of the best so far, and the final pick is the
candidate that scores best on held-out data. With rounds=1 this is the paper's method (v3 §2.2): "The top candidate
undergoes one round of feedback-conditioned refinement", pi* chosen from {pi, pi'} on held-out data.
What the LLM is shown is the Prompts plug-in (prompts.A4 is the paper's)."""
from typing import Protocol

from . import Method

N_SCORE = 12     # the first N_SCORE items of data score and feedback
N_PROBES = 3     # smoke-test sentences (for Paper code)


class Prompts(Protocol):
    def initial(self, layer: int, head: int, data: list) -> str:
        """prompt for the first program, data from evidence()"""

    def refine(self, code: str, score: dict, layer: int, head: int, data: list) -> str | None:
        """prompt to improve program, given its score on data"""


class Refinement(Method):
    def __init__(self, synth, prompts: Prompts, data, held_out, rounds=1, patience=None):
        """data, held_out: from evidence().
        patience: stop when no impove (None = inf patience)
        paper is reproduced by picking 1 round only
        synth : Synthesizer object (init.py)
        """
        self.synth = synth
        self.prompts = prompts
        self.data = data
        self.scoring = data[:N_SCORE]
        self.held_out = held_out
        self.rounds = rounds
        self.patience = patience
        self.probes = [d["sentence"] for d in data[:N_PROBES]]

    def __call__(self, layer, head):
        code, error, cost = self.synth.generate(self.prompts.initial(layer, head, self.data), self.probes)
        if code is None:
            return {"status": "failed", "error": error, "cost": cost}

        programs = {"initial": code}
        scores = {"initial": self.synth.score(code, layer, head, self.scoring)}
        best, stale, errors = "initial", 0, {}
        for r in range(1, self.rounds + 1):
            prompt = self.prompts.refine(programs[best], scores[best], layer, head, self.scoring)
            if prompt is None:
                break
            code, error, c = self.synth.generate(prompt, self.probes, sample=stale)
            cost += c
            name = f"refined{r}"
            if code is None:
                errors[name] = error
            else:
                programs[name] = code
                scores[name] = self.synth.score(code, layer, head, self.scoring)
            if code is not None and scores[name]["mean_iou"] > scores[best]["mean_iou"]:
                best, stale = name, 0
            else:
                stale += 1
            if self.patience is not None and stale >= self.patience:
                break

        held_out = {k: self.synth.score(c, layer, head, self.held_out)["mean_iou"] for k, c in programs.items()}
        chosen = max(held_out, key=held_out.get)
        return {"status": "ok", "programs": programs, "chosen": chosen, "iou": held_out[chosen],
                "scoring_iou": {k: s["mean_iou"] for k, s in scores.items()}, "held_out_iou": held_out,
                "refine_errors": errors, "cost": cost}
