"""
every query row with all its weights > min weight
examples as contrast pairs (if given like that)
refinement per row, only wrong ones
rule against hardcoded words, no if else case shit
"""
import random

import numpy as np

from .prompts import TASK
from .refinement import Prompts

N_EXAMPLES = 4     
MIN_WEIGHT = 0.02   
N_FEEDBACK = 3      # for refinement exmaples
ROW_ERROR = 0.2     # threshhold for row to be shown in feedback

RULES = """## Rules for the function

- It must work on new sentences with different words, names and sentence structure. Do NOT hard-code specific
  words, names, phrases or word lists taken from the examples.
- Base it on general properties: position (first token, previous token, distance), token identity and repetition
  (e.g. an earlier occurrence of the same token), token shape (capitalization, punctuation), part of speech and
  dependency structure from spaCy, embedding similarity.
- Prefer one general rule over many special cases."""


def render_rows(tokens, attention):
    lines = []
    for i in range(len(tokens)):
        row = attention[i, :i + 1]
        keys = [j for j in np.argsort(-row, kind="stable") if row[j] >= MIN_WEIGHT]
        lines.append(f"  '{tokens[i]}'[{i}] -> " + ", ".join(f"'{tokens[j]}'[{j}] {row[j]:.2f}" for j in keys))
    return "\n".join(lines)


def render_item(d, layer, head):
    return f'Sentence: "{d["sentence"]}"\n{render_rows(d["tokens"], d["attention"][layer, head].astype(np.float64))}'


def render_errors(tokens, real, pred):
    lines = []
    for i in range(len(tokens)):
        if np.abs(real[i, :i + 1] - pred[i, :i + 1]).sum() <= ROW_ERROR:
            continue
        fmt = lambda row: ", ".join(f"'{tokens[j]}'[{j}] {row[j]:.2f}"
                                    for j in np.argsort(-row[:i + 1], kind="stable") if row[j] >= MIN_WEIGHT)
        lines.append(f"  '{tokens[i]}'[{i}]\n    real:      {fmt(real[i])}\n    predicted: {fmt(pred[i])}")
    return "\n".join(lines) if lines else "  (every row within the tolerance)"


class Contrast(Prompts):
    def __init__(self, helpers, model):
        self.helpers = helpers
        self.model = model  # ModelRecipe: its name and token description go into the prompts

    def initial(self, layer, head, data):
        rng = random.Random(42 + layer * 1000 + head) # new rng
        examples = []
        for k, d in enumerate(rng.sample(data, min(N_EXAMPLES, len(data))), 1):
            if "contrast" in d:
                examples.append(f"Example {k}, pair:\nA. {render_item(d, layer, head)}\n"
                                f"B. {render_item(d['contrast'], layer, head)}")
            else:
                examples.append(f"Example {k}:\n{render_item(d, layer, head)}")
        pairs = ("\nThe examples come in pairs A / B: the two sentences differ only minimally. Compare each pair "
                 "to see what this head's attention depends on.\n") if "contrast" in data[0] else ""
        return f"""I'm analyzing attention head L{layer}H{head} of {self.model.name}. Below is its full attention pattern on
several sentences: for each query token, every key token it attends to with weight >= {MIN_WEIGHT}, highest first.
The weights of a row sum to 1; smaller weights are left out.
{pairs}
{chr(10).join(examples)}

{RULES}

{TASK.format(helpers=self.helpers, token_description=self.model.token_description)}"""

    def refine(self, code, score, layer, head, data):
        ok = [s for s in score["per_sentence"] if s["success"] and s["pred"] is not None]
        if not ok:
            return None
        chosen = ok[:N_FEEDBACK] + ok[-N_FEEDBACK:] if len(ok) > 2 * N_FEEDBACK else ok
        by_sentence = {d["sentence"]: d for d in data}
        blocks = []
        for k, s in enumerate(chosen, 1):
            d = by_sentence[s["sentence"]]
            blocks.append(f'### Sentence {k} (IoU = {s["iou"]:.3f})\nSentence: "{s["sentence"]}"\n'
                          + render_errors(d["tokens"], d["attention"][layer, head].astype(np.float64), s["pred"]))
        return f"""I'm refining the attention-prediction code for head L{layer}H{head} of {self.model.name}.

## Current code

```python
{code}
```

## Where it is wrong

The best and the worst scoring sentences (soft IoU, higher is better), best first. For each, every query row where
the prediction differs from the real attention by more than {ROW_ERROR} (total absolute difference), real vs
predicted; rows not shown are predicted well enough.

{chr(10).join(blocks)}

## What to change

Improve the code so it captures the general rule behind these errors, without making the sentences it already gets
right worse. Prefer changing or generalizing the rule over adding special cases.

{RULES}

{TASK.format(helpers=self.helpers, token_description=self.model.token_description)}"""
