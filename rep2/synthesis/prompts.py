import numpy as np

from .refinement import Prompts
from .views import format_head_examples, represent_comparison

TASK = """## Your task

Write a Python function `predict_attention_map(sentence: str, tokenizer) ->
tuple[list[str], np.ndarray]` that approximates this attention head's
behavior.

The function should:
1. Take a raw sentence string and the tokenizer as input
2. Return a tuple of (tokens, attention_matrix) where:
   - `tokens` is a list of {token_description} token strings (use the
     `tokenize` helper)
   - `attention_matrix` is an (n, n) numpy array where n = len(tokens)
   - Each row should sum to 1.0 (row-stochastic)
   - The matrix must be lower-triangular (causal mask): token i can
     only attend to tokens j <= i

## Available helper functions

The following helper functions are available in your execution
environment (do NOT redefine them):

```python
{helpers}
```

## Instructions

- Analyze the attention patterns carefully. Look for linguistic
  patterns like:
  - Positional patterns (attend to previous token, first token,
    self, etc.)
  - Syntactic patterns (attend to head of phrase, modifiers, etc.)
  - Mixed patterns (some positional bias + syntactic component)
- Use `tokenize()` to get tokens (NOT spacy tokenization)
- Use `align_tokens_to_spacy()` or `align_spacy_to_tokens()` if you need
  linguistic features from spacy
- Use `make_row_stochastic()` and `apply_causal_mask()` to finalize
  the matrix
- Your function will be called on new sentences not shown above

Write ONLY the function definition inside a single ```python code
block. Do not include import statements for numpy or the helpers
(they are pre-imported). Do not include test code or example usage."""


def inital(examples, layer, head, helpers, model):
    """paper A4"""
    return f"""I'm analyzing attention head L{layer}H{head} of {model.name}. Below are examples of
its attention patterns on several sentences. Each example shows, for
each query token, a sample of key tokens it attends to with their
attention weights.

{examples}

{TASK.format(helpers=helpers, token_description=model.token_description)}"""


def refine(code, feedback, layer, head, helpers, model):
    """(my) Claude: copied from paper (code/lib/program_synthesis.py, build_refinement_prompt), except: their "## Your task"
    is "## What to change" here and their contract at the end is our TASK (theirs asks for another signature).
    feedback: [(iou, comparison text), ...], best first, worst last"""
    blocks = "\n\n".join(
        f"### Sentence {i} (IoU = {iou:.4f})\n{rep}"
        for i, (iou, rep) in enumerate(feedback, 1))
    return f'''\
I'm refining the attention-prediction code for head L{layer}H{head} of {model.name}.

## Original code

```python
{code}
```

## Evaluation feedback

Each sentence below shows where the original code disagreed with the real
attention. Edges are grouped into "under-predicted" (real attention is higher
than predicted -- structure the code MISSES) and "over-predicted" (predicted is
higher than real -- structure the code HALLUCINATES), sorted by disagreement
magnitude. Agreeing self-attention edges are suppressed. Scoring is soft IoU,
where HIGHER IS BETTER. The first sentences are the best matches and the last
are the worst.

{blocks}

## What to change

The original code already scores well on most sentences. Make a MINIMAL, TARGETED
modification that handles the failure cases without degrading the cases that
already work.

CRITICAL: Start from the original code and ADD a small amount of new logic. Do
NOT rewrite the function from scratch. Preserve the original's self-attention
weights, decay rates, and overall structure exactly. Add a new code path (e.g.
an if-statement) that detects the specific pattern the original misses and
adjusts those weights only.

Think of it as: the original code is the default behavior; you are adding a
special-case handler that fires only when that pattern is detected and leaves
every other weight unchanged.

{TASK.format(helpers=helpers, token_description=model.token_description)}'''


N_FEEDBACK = 3  # best / worst sentences shown in the refinement prompt (their code)


class A4(Prompts):
    """ repro paper"""
    def __init__(self, helpers, model):
        self.helpers = helpers
        self.model = model  # ModelRecipe: its name and token description go into the prompts

    def initial(self, layer, head, data):
        return inital(format_head_examples(data, layer, head), layer, head, self.helpers, self.model)

    def refine(self, code, score, layer, head, data):
        feedback = self.feedback(score, layer, head, data)
        return refine(code, feedback, layer, head, self.helpers, self.model) if feedback else None

    """adapted from paper HeadContext.feedback"""
    def feedback(self, score, layer, head, data):
        """best-n then worst-n, as (iou, comparison_repr)."""
        ok = [s for s in score["per_sentence"] if s["success"] and s["pred"] is not None]
        if not ok:
            return []
        n = N_FEEDBACK
        chosen = ok[:n] + ok[-n:] if len(ok) > 2 * n else ok
        by_sentence = {d["sentence"]: d for d in data}
        out = []
        for s in chosen:
            d = by_sentence[s["sentence"]]
            out.append((s["iou"], represent_comparison(
                d["tokens"], d["attention"][layer, head].astype(np.float64), s["pred"], s["sentence"])))
        return out