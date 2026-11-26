import contextlib
import io
import json
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Protocol

import numpy as np
import pandas as pd

from ..models.base import load_tokenizer
from ..models.embeddings import embeddings
from ..models.registry import REGISTRY
from ..evaluation.metrics import iou_score
from ..evaluation.storage import append_jsonl, read_jsonl, write_atomic
from .helpers import helpers_source
from .sandbox import Sandbox, extract_code, undefined_names, validate_code

FUNC = "predict_attention_map"  # paper A.4
N_ATTEMPTS = 3   # when broken program attempt 3 times

class Method(Protocol):
    def __call__(self, layer: int, head: int) -> dict:
        """rudimentary contract
        status   important is "ok" if not "ok" check error
        cost     dollars spent on the head
        error    if not ok give error
        programs {name: code}, chosen (a name in programs), iou (the chosen program score by the methods criteria)
        **whatever tbd"""


"""copied from paper program_synthesis.py"""
def score_program(fn, tokenizer, sentences, real_attn_by_sentence):
    """Run `fn` over sentences, score each against real attention.

    Returns dict with mean_iou and a per-sentence list sorted best-first.
    A sentence the program fails on scores 0.0 and is marked unsuccessful.
    """
    per = []
    for sent in sentences:
        real = real_attn_by_sentence[sent]
        try:
            with contextlib.redirect_stderr(io.StringIO()):
                _, mat = fn(sent, tokenizer)
            mat = np.asarray(mat, dtype=np.float64)
            if mat.shape != real.shape:
                per.append({"sentence": sent, "iou": 0.0, "success": False,
                            "error": f"shape {mat.shape} != {real.shape}", "pred": None})
                continue
            per.append({"sentence": sent, "iou": iou_score(real, mat),
                        "success": True, "error": None, "pred": mat})
        except Exception as e:
            per.append({"sentence": sent, "iou": 0.0, "success": False,
                        "error": f"{type(e).__name__}: {e}", "pred": None})
    ok = [s for s in per if s["success"]]
    per.sort(key=lambda s: -s["iou"])          # best first
    return {
        "mean_iou": float(np.mean([s["iou"] for s in per])) if per else 0.0,
        "num_success": len(ok),
        "num_fail": len(per) - len(ok),
        "per_sentence": per,
    }


class Synthesizer:
    def __init__(self, model_id, llm):
        self.model = REGISTRY[model_id]  # name and tokenizer description for the prompts
        self.tokenizer = load_tokenizer(model_id)
        self.helpers = helpers_source(model_id)   # also goes into the prompt, so the LLM sees what it can call
        self.sandbox = Sandbox(self.helpers)
        self.llm = llm
        # load spacy, and give the helpers the embedding matrix (read alone, not by loading the model, see models/embeddings.py)
        self.sandbox.ns["_get_nlp"]()
        self.sandbox.ns["_emb"] = embeddings(model_id)  # _get_embeddings() returns it; the helper text stays as it is

    """adapted from paper  HeadContext.generate: function name from Appendix4. reproduce A4-like"""
    def generate(self, prompt, probes, sample=0):
        """LLM call -> (validated, code or None, last error, cost).
        (addition to paper code) sample: newe number to get a new answer and not cached (i.e. its keyed on sample too)"""
        cost = 0.0
        for attempt in range(N_ATTEMPTS):
            p = prompt if attempt == 0 else (
                prompt + f"\n\n(Note: attempt {attempt+1} -- previous code failed with: {err})")
            try:
                resp, usage = self.llm(p, sample)
                cost += usage["cost"]
            except Exception as e:
                err = f"api error: {type(e).__name__}: {e}"; continue
            code = extract_code(resp)
            if code is None:
                err = "no python code block in response"; continue
            ok, err = validate_code(code, FUNC)
            if not ok:
                continue
            missing = undefined_names(code, self.sandbox.helper_names | {"np", "Tuple",
                                      "PreTrainedTokenizerBase"})
            if missing:
                err = f"calls undefined helpers: {sorted(missing)}"; continue
            for sentence in probes:
                ok, err = self.sandbox.smoke(code, FUNC, self.tokenizer, sentence)
                if not ok:
                    break
            if not ok:
                continue
            return code, "", cost
        return None, err, cost

    def score(self, code, layer, head, data):
        real = {d["sentence"]: d["attention"][layer, head].astype(np.float64) for d in data}
        return score_program(self.sandbox.load(code, FUNC), self.tokenizer, [d["sentence"] for d in data], real)


def program_name(layer, head):
    """name of a program. this _L#H# suffix a head's intended program"""
    return f"prog_L{layer}H{head}"


def run(run_dir, heads, method: Method, workers):
    """method(layer, head) for all head not in run_dir/log.jsonl
    Failures are retried on the next run
    
    Also writes run_dir/best_fits.csv: per head its own program and that programs IoU
    Used for the best fit the bestfit/seleect step in run.py
    kinda hotfix design TODO fix but its what the paper did so need be compatible anyways
    
    thank claude it works with multiple threads and nice logging
    """
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "log.jsonl"
    done = {(e["layer"], e["head"]) for e in _entries(log_path) if e["status"] == "ok"}
    todo = [h for h in heads if h not in done]
    print(f"{len(todo)} heads to do, {len(heads) - len(todo)} already ok in {log_path}")
    lock = threading.Lock()

    def one(lh):
        layer, head = lh
        try:
            entry = {"layer": layer, "head": head, **method(layer, head)}
        except Exception as e:
            entry = {"layer": layer, "head": head, "status": "crashed", "error": f"{type(e).__name__}: {e}", "cost": 0.0}
        with lock:
            if entry["status"] == "ok":
                write_atomic(run_dir / f"L{layer}H{head}.py", (entry["programs"][entry["chosen"]] + "\n").encode())
            append_jsonl(log_path, entry)
            result = f"IoU {entry['iou']:.3f} ({entry['chosen']})" if entry["status"] == "ok" else entry["error"]
            print(f"L{layer}H{head}: {entry['status']}, {result}, ${entry['cost']:.4f}")

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(one, todo))

    entries = _entries(log_path)
    latest = {(e["layer"], e["head"]): e for e in entries}  
    ok = [e for e in latest.values() if e["status"] == "ok"]
    print(f"\n{len(ok)}/{len(latest)} heads ok, total ${sum(e['cost'] for e in entries):.4f}")
    if ok:
        print(f"mean IoU {np.mean([e['iou'] for e in ok]):.3f}, chosen: {dict(Counter(e['chosen'] for e in ok))}")
    best_fits = pd.DataFrame([{"layer": e["layer"], "head": e["head"], "best_program": program_name(e["layer"], e["head"]),
                   "best_iou": e["iou"]} for e in ok])
    write_atomic(run_dir / "best_fits.csv", best_fits.to_csv(index=False).encode())


def load_run(run_dir, model_id):
    """{program_name: fn}  | fn(text, tokenizer) -> (tokens, attn_mx)
     helpers are loaded once (init)"""
    sandbox = Sandbox(helpers_source(model_id))
    sandbox.ns["_emb"] = embeddings(model_id)  # see Synthesizer: no model load for embedding_similarity
    programs = {}
    for path in sorted(Path(run_dir).glob("L*H*.py")):
        layer, head = map(int, path.stem[1:].split("H"))
        programs[program_name(layer, head)] = sandbox.load(path.read_text(), FUNC) # FUNC own namespace
    return programs


def _entries(log_path):
    return read_jsonl(log_path)  # "safe" read recognise brkone line abit