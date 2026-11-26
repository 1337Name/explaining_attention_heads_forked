""" load tiny stories functions (mostly 1:1 from the paperse notebook) 
added "repeaetdstories". """

from __future__ import annotations

import json
import random
from pathlib import Path

from ..evaluation.measures import PerplexityIncrease
from .task import Task

DATASET = "roneneldan/TinyStories"
SPLIT = "train"
MIN_WORDS, MAX_WORDS = 15, 60
POOL_FACTOR = 3  # collect 3n stories before shuffling
PAPER_SEED = 42  # must stay 42 to get the right  stories fom shuffle
DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def load_tinystories(n: int = 1000, cache_path: Path | None = None) -> list[str]:
    """paper's load_tinystories(n) somewhat adapted. add path argument, no retry logic, global vars instead of hardcoded numbers"""
    cache_path = cache_path or DATA_DIR / f"tinystories_{n}.json"
    if cache_path.exists():
        return json.loads(cache_path.read_text())

    from datasets import load_dataset

    pool: list[str] = []
    for item in load_dataset(DATASET, split=SPLIT, streaming=True):
        text = item["text"].strip()
        if MIN_WORDS <= len(text.split()) <= MAX_WORDS:
            pool.append(text)
        if len(pool) >= n * POOL_FACTOR:
            break
    random.Random(PAPER_SEED).shuffle(pool)
    stories = pool[:n]

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(stories, indent=1))
    return stories


def prepare_sentence(sent: str, mode: str = "last_word") -> str:
    """also from paper notebeook"""
    words = sent.split()
    if len(words) <= 3:
        return sent
    return " ".join(words[:-1]) if mode == "last_word" else sent


def perplexity_eval_stories(n_eval: int = 5) -> list[str]:
    """also from paper"""
    return [prepare_sentence(s, "last_word") for s in load_tinystories(1000)[:n_eval]]


def iou_comparison_stories(n: int = 100) -> list[str]:
    """claude: The stories the paper's IoU comparison (Figure 3) uses: the 1000 stories reshuffled with
    random.Random(42), first n (code/port_old_plots.py, lines 127-132). Whole stories, no word
    dropped. They overlap with the stories best-fit selection scored on."""
    shuffled = load_tinystories(1000)[:]
    random.Random(PAPER_SEED).shuffle(shuffled)
    return shuffled[:n]


def repeated_stories(n : int = 50):
    """ simple wrapper returns pair (s,s) 
    the problem why need to pass like this is need have the posiion we need the tokenizer
    tokenizer is depended on model , we cant know it
    passing the concat sentence we would need the position of repeat, imposible without tokenized (unless rederiving which is even uglier)
    
    because its cached per n to presserve order load all 1000 then cut
    """
    return [(s, s) for s in load_tinystories(1000)[5:5 + n]]


class TinyStories(Task):
    """TinyStories on one model: no right answer and no known circuit; programs are generated from it and it measures
    what a replacement does to plain text (perplexity)."""

    def __init__(self, name, model_id):
        self.name = name
        self.model_id = model_id

    def synthesis_data(self):
        """[500:700] synthesis data, [700:750] held-out; whole stories, no truncation (paper §2.1)"""
        stories = load_tinystories(1000)
        return stories[500:700], stories[700:750]

    def test_texts(self):
        """stories 700-729, as in the results so far; part of the held-out set of a run generated on TinyStories"""
        return load_tinystories(1000)[700:730]

    def circuit(self):
        return []

    def measure(self, backend):
        return PerplexityIncrease(backend, self.measure_texts())

    def measure_texts(self):
        return perplexity_eval_stories(20)


TINYSTORIES_GPT2 = TinyStories("tinystories_gpt2", "gpt2")
