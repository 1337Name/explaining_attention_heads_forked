"""what goes into the replaced heads"""
import hashlib
from pathlib import Path

from ..replacement import baselines
from ..replacement.patterns import BaselinePatterns, ProgramLibrary, ProgramPatterns, intended_programs, load_best_fits, load_programs
from ..replacement.replacers import Prune, Substitute
from ..synthesis import load_run

REP2 = Path(__file__).resolve().parent.parent
OUT = REP2 / "out"
BEST_FIT = "_best_fit"  # source suffix: <library>_best_fit (the source name is also the csv name, so no ":" etc.)
BASELINES = {"first_token": baselines.first_token, "lower_diagonal": baselines.lower_diagonal,
             "true_random": baselines.true_random, "random_token": baselines.random_token}


def make_source(name, model_id, tokenizer):
    """source name -> (replacer, pattern source or None if it has no patterns, fingerprint or None).
    fingerprint identifies the programs a source runs -> important for cache
    Only program sources have stored, baselines and zeroing are cheap and need no store."""
    if name in ("unmodified", "zero"):
        return Prune(), None, None
    if name in BASELINES:
        source = BaselinePatterns(tokenizer, BASELINES[name])
        return Substitute(source), source, None
    best_fit = name.endswith(BEST_FIT)
    library = name.removesuffix(BEST_FIT)
    if library == "paper":
        files = [REP2 / "data" / "gpt2_programs.py"]
        programs = load_programs(files[0])
    else:
        files = sorted((OUT / "libraries" / library).glob("L*H*.py"))
        programs = load_run(OUT / "libraries" / library, model_id)
    lib = ProgramLibrary(programs, tokenizer)
    assignment_file = OUT / "reproduction" / library / "best_fits.csv"
    heads = load_best_fits(assignment_file) if best_fit else intended_programs(lib)
    source = ProgramPatterns(lib, heads)
    digest = hashlib.sha256()
    for f in files:
        digest.update(f.read_bytes())
    digest.update(repr(sorted(heads.items())).encode())
    return Substitute(source), source, digest.hexdigest()[:12]
