""" basically Adapter for data/ioi_dataset.py. Prepare hwo we need and seed it because its unseeded arnodm there """


import random
from dataclasses import dataclass
from ..data import ioi_dataset as paper
from ..evaluation.measures import LogitDiff
from . import known_heads
from .task import Node, Task

@dataclass(frozen=True)
class IOIPrompt:
    context : str
    io: str
    s: str

def ioi_prompts(n, templates, names, seed=0) -> list[IOIPrompt]:
    random.seed(seed) # bcause paper doesnt have seed
    raw = paper.gen_prompt_uniform(templates, names, paper.NOUNS_DICT, n, symmetric=False)
    return [IOIPrompt(p["text"].rsplit(" ", 1)[0], p["IO"], p["S"]) for p in raw]  # every template ends in the IO name


def swap_s2(p: IOIPrompt) -> str:
    """the minimal contrast to a prompt: S2 (the last mention of S) replaced by IO, which flips the right answer"""
    before, _, after = p.context.rpartition(" " + p.s)
    return before + " " + p.io + after


class IOI(Task):

    def __init__(self, name, model_id, circuit, contrast=None):
        self.name = name
        self.model_id = model_id
        self._circuit = circuit
        self.contrast = contrast

    def synthesis_data(self):
        prompts = split(250)["train"]
        items = [p.context if self.contrast is None else (p.context, self.contrast(p)) for p in prompts]
        return items[:200], items[200:]

    def test_prompts(self):
        return split(100)["test"]

    def test_texts(self):
        return [p.context for p in self.test_prompts()]

    def circuit(self):
        return self._circuit

    def measure(self, backend):
        return LogitDiff(backend, self.test_prompts())

    def measure_texts(self):
        return self.test_texts()  # LogitDiff runs the model on each test prompt's context


def split(n, seed=0) -> dict[str, list[IOIPrompt]]:
    """train / test with each have ABBA and BABA templates. Train/Test split on names too. """
    names = random.Random(seed).sample(paper.NAMES, len(paper.NAMES))
    half = len(names) // 2
    train = paper.ABBA_TEMPLATES[:10] + paper.BABA_TEMPLATES[:10]
    test = paper.ABBA_TEMPLATES[10:] + paper.BABA_TEMPLATES[10:]
    return {"train": ioi_prompts(n, train, names[:half], seed), "test": ioi_prompts(n, test, names[half:], seed + 1)}

# 28 heads y (IOI roles from ioi paper, induction from ARENA)
GPT2_CIRCUIT = [Node(layer, head, role) for (layer, head), role in known_heads.roles().items()]
IOI_GPT2 = IOI("ioi_gpt2", "gpt2", GPT2_CIRCUIT)
IOI_PAIRS_GPT2 = IOI("ioi_pairs_gpt2", "gpt2", GPT2_CIRCUIT, contrast=swap_s2)
