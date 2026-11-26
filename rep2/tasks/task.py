"""Protocol/Dataclass defintion. What generation and evaluation need from a task. A task is one task on one model."""
from dataclasses import dataclass
from typing import Protocol

from ..evaluation.measures import Measure
from ..models.base import Head, all_heads


@dataclass(frozen=True)
class Node:
    layer: int
    head: int
    role: str
    position: str = "all"


class Task(Protocol):
    name: str
    model_id: str

    def synthesis_data(self) -> tuple[list, list]:
        """(data, held_out) to generate programs from: texts, or (text, contrast) pairs for prompts that show pairs.
        held_out only makes the final pick."""

    def test_texts(self) -> list[str]:
        """texts that IoU against the real attention is measured on"""

    def circuit(self) -> list[Node]:
        """the known circuit for this model, [] if none"""

    def measure(self, backend) -> Measure:
        """the task's metric on its test data; returns at least {"accuracy"} for tasks with a right answer"""

    def measure_texts(self) -> list[str]:
        """the texts measure() runs the model on, so the patterns for them can be computed beforehand"""


def select_heads(task: Task, spec: str) -> list[Head]:
    """spec: "all", "circuit" (the task's circuit) , "L,H L,H ..." """
    if spec == "all":
        return all_heads(task.model_id)
    if spec == "circuit":
        return list(dict.fromkeys((n.layer, n.head) for n in task.circuit()))
    return [tuple(map(int, x.split(","))) for x in spec.split()]
