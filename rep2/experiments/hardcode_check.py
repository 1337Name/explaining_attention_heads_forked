"""Word literals in programs (string constants that are words, minus spaCy labels) + IoU on TinyStories 700-750.

Usage (from the repo root):  venv/bin/python -m rep2.experiments.hardcode_check > rep2/out/evaluation/hardcode_check.log
"""
import ast, glob, re
import numpy as np, spacy
from rep2.tasks import known_heads
from rep2.models.base import load_tokenizer
from rep2.evaluation.evidence import evidence
from rep2.tasks import TASKS
from rep2.evaluation.metrics import iou_score
from rep2.replacement.patterns import ProgramLibrary
from rep2.synthesis import load_run
from rep2.tasks.tinystories import load_tinystories
nlp = spacy.load("en_core_web_sm")
labels = set()
for pipe in ("tagger", "parser", "ner", "morphologizer", "attribute_ruler"):
    if pipe in nlp.pipe_names:
        try: labels |= set(nlp.get_pipe(pipe).labels)
        except Exception: pass
labels |= {"ADJ","ADP","ADV","AUX","CCONJ","DET","INTJ","NOUN","NUM","PART","PRON","PROPN","PUNCT","SCONJ","SYM","VERB","X","ROOT","SPACE"}
def words(path):
    out = set()
    for n in ast.walk(ast.parse(open(path).read())):
        if isinstance(n, ast.Constant) and isinstance(n.value, str):
            s = n.value.strip().lstrip("Ġ")
            if re.fullmatch(r"[A-Za-z]{2,}", s) and s not in labels and s.lower() not in {l.lower() for l in labels}:
                out.add(s)
    return out
tok = load_tokenizer("gpt2")
held = evidence(TASKS["tinystories_gpt2"], load_tinystories(1000)[700:750], list(known_heads.roles()))
for run in ("ioi_r6", "ioi_contrast_r6"):
    per = {p.split("/")[-1][:-3]: words(p) for p in glob.glob(f"rep2/out/libraries/{run}/L*H*.py")}
    n_with = sum(bool(w) for w in per.values()); total = sum(len(w) for w in per.values())
    lib = ProgramLibrary(load_run(f"rep2/out/libraries/{run}", "gpt2"), tok)
    ious = []
    for (l, h) in known_heads.roles():
        v = []
        for d in held:
            m = lib.run(f"prog_L{l}H{h}", d["sentence"])
            v.append(0.0 if m is None or m.shape != d["attention"][l, h].shape else iou_score(d["attention"][l, h].astype(float), m))
        ious.append(np.mean(v))
    print(f"{run}: {n_with}/28 programs contain word literals ({total} distinct words total); TinyStories IoU median {np.median(ious):.2f}")
    for k, w in sorted(per.items(), key=lambda x: -len(x[1]))[:6]:
        print(f"   {k}: {len(w)} e.g. {sorted(w)[:12]}")
