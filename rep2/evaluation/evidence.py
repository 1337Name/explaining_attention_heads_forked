""" Responsible fo for get the real attention. why like this?

we need the cluster only to produce thee matrices. Thats it it should take like less time
produce pki (cause it nested) files fo reesult -> transfer to "main" machine.
 Use this now to generate, dont need no cluster to call claude api
Further this will be used to calculate iou werever needed

call saved as out/evidence/<task>/<key>.pkl, key = hash of (model, heads, texts)
the cli also writes out/embeddings/<model>.npy: copy both folders to the generating machine

to run:
  python -m rep2.run evidence <task> [--heads circuit|all|"L,H ..."]"""
import argparse
import functools
import hashlib
import json
import pickle
from pathlib import Path

import numpy as np

from .storage import write_atomic

OUT = Path(__file__).resolve().parent.parent / "out" / "evidence"
N_IOU = 30  # test texts per task that evaluate measures IoU on


def evidence(task, texts, heads, backend=None):
    """[{"sentence", "tokens", "attention": {(layer, head): [n, n] float16}}]
   Cached from pki file if computed before"""
    heads = sorted(set(map(tuple, heads)))
    key = hashlib.sha256(json.dumps({"model": task.model_id, "heads": heads, "texts": texts}).encode()).hexdigest()[:16]
    path = OUT / task.name / f"{key}.pkl"
    if path.exists():
        return pickle.loads(path.read_bytes())

    backend = backend or _backend(task.model_id)
    tokenizer = backend.tokenizer

    def item(s):
        return {"sentence": s, "tokens": tokenizer.convert_ids_to_tokens(tokenizer(s)["input_ids"]),
                "attention": {h: m.astype(np.float16) for h, m in backend.attention(s, heads).items()}}

    items = [{**item(t[0]), "contrast": item(t[1])} if isinstance(t, tuple) else item(t) for t in texts]
    write_atomic(path, pickle.dumps(items))
    return items


@functools.cache
def _backend(model_id):
    """one model"""
    from ..models.registry import make_tl_backend
    return make_tl_backend(model_id)


def cli(argv):
    """ idk if this is smart but whateverr the ai can maintain"""
    from ..models.embeddings import embeddings
    from ..tasks import TASKS
    from ..tasks.task import select_heads

    ap = argparse.ArgumentParser(prog="python -m rep2.run evidence")
    ap.add_argument("task", choices=sorted(TASKS))
    ap.add_argument("--heads", default="circuit", help="'circuit' (the task's circuit), 'all' or 'L,H L,H ...'")
    a = ap.parse_args(argv)

    task = TASKS[a.task]
    heads = select_heads(task, a.heads)
    data, held_out = task.synthesis_data()
    for name, texts in (("synthesis data", data), ("held-out", held_out), ("IoU test texts", task.test_texts()[:N_IOU])):
        evidence(task, texts, heads)
        print(f"[evidence] {task.name}: {name}, {len(texts)} texts x {len(heads)} heads", flush=True)
    # generation also needs the model's embeddings (synthesis helpers): written here, where the weights already are,
    # so out/embeddings/ goes to the generating machine with out/evidence/ instead of it downloading a weight shard
    print(f"[evidence] embeddings {embeddings(task.model_id).shape}", flush=True)
