# benchmarks.py
"""The paper's six multiple-choice benchmarks (run log cell 20), as Questions. Only the dataset formats
live here; how a model is scored on them is the Accuracy measure (measures.py)."""
import json
from dataclasses import dataclass
from pathlib import Path

from datasets import load_dataset

PIQA_PATH = Path(__file__).resolve().parent.parent / "data" / "piqa_val.jsonl"


@dataclass(frozen=True)
class Question:
    context: str
    options: list
    answer: int  # index into options


def hellaswag(n):
    rows = load_dataset("Rowan/hellaswag", split="validation").select(range(n))
    return [Question(r["ctx"], r["endings"], int(r["label"])) for r in rows]


def piqa(n):
    rows = [json.loads(line) for line in PIQA_PATH.read_text().splitlines()][:n]
    return [Question(r["goal"], [r["sol1"], r["sol2"]], int(r["label"])) for r in rows]


def sciq(n):
    rows = load_dataset("allenai/sciq", split="validation").select(range(n))
    return [Question(r["question"], [r["distractor1"], r["distractor2"], r["distractor3"], r["correct_answer"]], 3)
            for r in rows]


def arc_easy(n):
    rows = load_dataset("allenai/ai2_arc", "ARC-Easy", split="validation").select(range(n))
    return [Question(r["question"], r["choices"]["text"], r["choices"]["label"].index(r["answerKey"]))
            for r in rows if r["answerKey"] in r["choices"]["label"]]  # paper skips these too


def social_iqa(n):
    rows = load_dataset("lighteval/siqa", split="validation").select(range(n))
    return [Question(r["context"].strip() + " " + r["question"].strip(),
                     [r["answerA"], r["answerB"], r["answerC"]], int(r["label"]) - 1) for r in rows]


def copa(n):
    rows = load_dataset("aps/super_glue", "copa", split="validation").select(range(min(n, 100)))
    return [Question(r["premise"].rstrip(".") + (" because" if r["question"] == "cause" else " so"),
                     [r["choice1"], r["choice2"]], r["label"]) for r in rows]


BENCHMARKS = {"HellaSwag": hellaswag, "PIQA": piqa, "SciQ": sciq,
              "ARC-Easy": arc_easy, "Social IQA": social_iqa, "COPA": copa}

