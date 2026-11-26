"""Adapter for data/entity_tracking/"""
import json
import random
from functools import cache
from pathlib import Path

from ..evaluation.measures import TopOneAccuracy
from .task import Node, Task

DATA = Path(__file__).resolve().parent.parent / "data" / "entity_tracking"
LINES_PER_SCENE = 7
N_TEST = 500  # the paper evaluation 500 lines


@cache
def items() -> list[tuple[str, str]]:
    """(prompt, answer) per line of dataset.jsonl"""
    with open(DATA / "dataset.jsonl", encoding="utf-8") as f:
        sentences = [json.loads(line)["sentence"] for line in f]
    # copied from paper prompt is without last word :-1, answer is the last worod
    return [(" ".join(s.split(" ")[:-1]), s.split(" ")[-1][:-1]) for s in sentences]


def load_circuit(file: str) -> list[Node]:
    """ircuit json -> Nodes."""
    position = {"struct_reader": "prev_query_label", "pos_transmitter": "last", "pos_detector": "query_label",
                "value_fetcher": "last"}
    with open(DATA / file) as f:
        roles = json.load(f)
    return [Node(layer, head, role, position[role]) for role, heads in roles.items() for layer, head in heads]


def other_box(line: int) -> str:
    """same scene with another box in the question. One token different in question, answer different. """
    scene, box = divmod(line, LINES_PER_SCENE) 
    return items()[scene * LINES_PER_SCENE + (box + 1) % LINES_PER_SCENE][0] # abuse the layout of file


class EntityTracking(Task):

    def __init__(self, name, model_id, circuit, contrast=None):
        self.name = name
        self.model_id = model_id
        self._circuit = circuit
        self.contrast = contrast  # line -> contrast prompt, for prompts that show pairs

    def synthesis_data(self):
        """arange 250 scenes. 200 data, 50 held-out"""
        rng = random.Random(0)
        lines = [s * LINES_PER_SCENE + rng.randrange(LINES_PER_SCENE) for s in range(500, 750)]
        data = [items()[l][0] if self.contrast is None else (items()[l][0], self.contrast(l)) for l in lines]
        return data[:200], data[200:]

    def test_items(self):
        return items()[:N_TEST]

    def test_texts(self):
        return [prompt for prompt, _ in self.test_items()]

    def circuit(self):
        return self._circuit

    def measure(self, backend):
        return TopOneAccuracy(backend, self.test_items())

    def measure_texts(self):
        return self.test_texts()  # TopOneAccuracy runs the model on each test prompt


# 72 nodes, 67 heads 
LLAMA_CIRCUIT = load_circuit("llama_circuit.json")
ENTITY_TRACKING_LLAMA7B = EntityTracking("entity_tracking_llama7b", "huggyllama/llama-7b", LLAMA_CIRCUIT)
ENTITY_TRACKING_PAIRS_LLAMA7B = EntityTracking("entity_tracking_pairs_llama7b", "huggyllama/llama-7b", LLAMA_CIRCUIT,
                                               contrast=other_box)
