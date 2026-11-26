"""
Basically a new eval (datset, metric) is a new measure"""
from __future__ import annotations

from typing import Protocol, Sequence

import numpy as np

from ..models.base import Head
from .metrics import mean_logprob, next_token_acc, perplexity
from ..replacement.replacers import Replacer


class Measure(Protocol):
    def __call__(self, replacer: Replacer, heads: Sequence[Head]) -> dict: ...


class PerplexityIncrease(Measure):
    """% perplexity increase vs the default model"""

    def __init__(self, backend, stories):
        self.backend = backend
        self.stories = stories
        self.baseline = [perplexity(backend.logits(s)) for s in stories]

    def __call__(self, replacer, heads):
        replacements = [replacer(heads, s) for s in self.stories]
        ppl = [perplexity(self.backend.logits(s, r.patterns, r.zero_heads)) for s, r in zip(self.stories, replacements)]
        replaced = sum(len(r.patterns) + len(r.zero_heads) for r in replacements)
        return {"increase": float(np.mean([(p - b) / b * 100 for p, b in zip(ppl, self.baseline)])),
                "coverage": replaced / (len(heads) * len(self.stories)) if heads else 1.0}


class Accuracy(Measure):
    """T accuracy on each benchmark, {"HellaSwag": 0.31, ...}.
     answer is define by highest meanlogprob"""

    def __init__(self, backend, benchmarks):
        self.backend = backend
        self.benchmarks = benchmarks  # {name: [Question, ...]}

    def __call__(self, replacer, heads):
        return {name: float(np.mean([self._is_correct(q, replacer, heads) for q in questions]))
                for name, questions in self.benchmarks.items()}

    def _is_correct(self, question, replacer, heads):
        scores = [self._option_score(question.context, option, replacer, heads) for option in question.options]
        return np.argmax(scores) == question.answer

    def _option_score(self, context, option, replacer, heads):
        text = context + " " + option  # programs and model see context and option together
        r = replacer(heads, text)
        result = self.backend.logits(text, r.patterns, r.zero_heads)
        return mean_logprob(result, start=self.backend.tokenize(context).shape[1])


class ContinuationEval(Measure):
    """ put a space betweent eh pairs keep in mind,
     Basically similar as the above  it "skips" evaluatingthe context giving a more clean measure of what is tested"""
    def __init__(self, backend, pairs):
        self.backend = backend
        self.pairs = pairs
        # todo: shift log to get rid of really ugly tokenize to get the offset it should be a nicer way
        self.items = [(c + " " + t, backend.tokenize(c).shape[1]) for c, t in pairs]  # (text, start)
        self.baseline = [perplexity(backend.logits(text), start) for text, start in self.items]

    def __call__(self, replacer, heads):
        ppl, acc = [], []
        for text, start in self.items:
            r = replacer(heads, text)
            result = self.backend.logits(text, r.patterns, r.zero_heads)
            ppl.append(perplexity(result, start))
            acc.append(next_token_acc(result,start))
        return {"increase": float(np.mean([(p - b) / b * 100 for p, b in zip(ppl, self.baseline)])),
                "accuracy": float(np.mean(acc))}



class LogitDiff(Measure):
    """ lgoit diff from ioi task literally just diff on raw logits at last layer""" 
    def __init__(self, backend, prompts):
        self.backend = backend
        self.prompts = prompts
        tokenize_name = lambda name : int(backend.tokenize(" " + name)[0,0]) # it shoudl be only 1 item if dataset is correct!
        self.answers = [(tokenize_name(p.io), tokenize_name(p.s)) for p in prompts]
        self.baseline = float(np.mean([self._diff(p.context, a) for p,a in zip(prompts, self.answers)])) 

    def __call__(self, replacer, heads):
        diffs = []
        for p, answer in zip(self.prompts, self.answers):
            r = replacer(heads, p.context)
            diffs.append(self._diff(p.context, answer, r.patterns, r.zero_heads))
        mean = float(np.mean(diffs))
        # accuracy = share of prompts where IO beats S ("% correct"); logit diff as the second number
        return {"accuracy": float(np.mean([d > 0 for d in diffs])), "logit_diff": mean}
    
    def _diff(self, context, answer, patterns=None, zero_heads=()):
        io, s = answer
        last = self.backend.logits(context, patterns, zero_heads).logits[0, -1]
        return float(last[io] - last[s])


def answer_token(backend, context: str, answer: str) -> int:
    """the first token that context + " " + answer has after context. i.e. the token the model must predict next.
    GPT-2 "Ġword", SentencePiece "▁word", with or without BOS"""
    ctx = backend.tokenize(context)[0].tolist()
    full = backend.tokenize(context + " " + answer)[0].tolist()
    if full[:len(ctx)] != ctx:
        raise ValueError(f"adding the answer changes how the context is tokenized: {context!r} + {answer!r}")
    return full[len(ctx)]


class TopOneAccuracy(Measure):
    """accuracy on if argmax is the answer"""

    def __init__(self, backend, items):
        self.backend = backend
        self.contexts = [c for c, _ in items]
        self.answers = [answer_token(backend, c, a) for c, a in items]

    def __call__(self, replacer, heads):
        hits, probs = [], []
        for context, answer in zip(self.contexts, self.answers):
            r = replacer(heads, context)
            last = self.backend.logits(context, r.patterns, r.zero_heads).logits[0, -1].float()  # fp16 models: softmax in fp32
            hits.append(int(last.argmax()) == answer)
            probs.append(float(last.softmax(-1)[answer]))
        return {"accuracy": float(np.mean(hits)), "answer_prob": float(np.mean(probs))}