"""The paper's GPT-2 experiments, each step compared to the paper's committed numbers:
(each step writes into out/reproduction/<library>/, see Usage)

  check    TL gpt2 = HF gpt2, hooks work, TL = paper attention code
  select   best program per head on TinyStories        -> best_fits.csv
  iou      IoU comparison, paper v3 Figure 3            -> iou_comparison.csv
  sweep    perplexity sweep, chosen + pruning (Fig 5a)  -> ppl_sweep_{chosen,pruning}.csv
  baselines  same sweep with baseline patterns: lower diagonal, true random, random program,
             first token, intended programs            -> ppl_sweep_<name>.csv
  zero_check  zero vs first-token on 50 stories: is the pruning bump real? -> ppl_sweep_{pruning,first_token}_50stories.csv
  repeated  induction check: same order, chosen / pruning / first token, on TinyStories and on
            repeated stories (perplexity + copy accuracy on the 2nd copy) -> repeated.csv
  induction  best programs vs. best with the induction heads given an induction program, on TinyStories
             and repeated stories                                   -> induction.csv
  benchmarks  6 benchmarks, chosen + zero at 10 levels (Fig 6) -> benchmarks.csv  (~3-4 h on CPU)
  viewer   attention viewer: real GPT-2 / best / intended / induction program on the heads with a known role,
           2 repeated stories + 2 TinyStories + 2 IOI prompts  -> viewer.html
  figures  figure3_iou, figure5a_sweep, figure_baselines, figure6_benchmarks, figure_zero_check, figure_repeated, figure_induction (.png)

Usage:  python -m rep2.run paper [steps...] [--quick] [--library <run>]     (no steps = all, in order)
Outputs go to out/reproduction/<library>/: "paper" for the paper's programs, else the run's name.
--library <run>: use the programs of out/libraries/<run> (python -m rep2.run generate) instead of the paper's
                 data/gpt2_programs.py. Starts from the run's best_fits.csv (from synthesis: each head's own
                 program), so "best" = own program and no select is needed; select replaces it with the best fit
                 across the run's programs.
iou, sweep, baselines and benchmarks use best_fits.csv, so with the paper's programs run select first.
--quick: few stories/heads, only to check everything runs (numbers won't match the paper).
"""
import logging
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from . import figures, iou_comparison
from ..evaluation.measures import Accuracy, ContinuationEval, PerplexityIncrease
from ..evaluation.sweep import run_sweep
from ..models.registry import make_hf_backend, make_tl_backend
from ..replacement import baselines
from ..replacement.patterns import (BaselinePatterns, InductionPatterns, Override, ProgramLibrary, ProgramPatterns,
                                    RealAttention, intended_programs, load_best_fits, load_programs, random_assignment)
from ..replacement.replacers import Prune, Substitute
from ..report.provenance import log_run
from ..report.viewer import write_viewer
from ..synthesis import load_run
from ..tasks import known_heads
from ..tasks.benchmarks import BENCHMARKS
from ..tasks.ioi import split
from ..tasks.tinystories import iou_comparison_stories, load_tinystories, perplexity_eval_stories, repeated_stories
from .selection import select_best_programs

DATA = Path(__file__).resolve().parent.parent / "data"
PAPER = DATA / "paper_results"
OUT = Path(__file__).resolve().parent.parent / "out"

# Medians (%) of the paper's Figure 3 boxes. From its committed cache (code/port_old_plots.py), except
# true_random, which the cache doesn't have: read off the v3 figure. The paper's random_token also
# draws future positions, ours doesn't, so that one is not expected to match.
PAPER_FIG3_MEDIANS = {"random_token": 0.8, "true_random": 16.5, "lower_diagonal": 19.1, "intended": 44.0, "best": 59.9}
LEVELS = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.75, 1.00]  # share of heads replaced (run log cell 20)


def check(backend, library, quick):
    """TL gpt2 is the same model as HF gpt2, its hook does something, and it replaces heads exactly
    like the paper's own attention code does."""
    story = load_tinystories(1000)[0]
    print(f"\n[check] TL vs plain HF, no replacement: max |logit diff| {backend.check_fidelity(story):.1e}")
    print(f"[check] TL, one head set to first-token: logits change by {backend.check_hook_works(story):.2f}")

    best_fits = load_best_fits(PAPER / "best_fits_gpt2_v2.csv")
    heads = list(best_fits)[:20]
    replacements = {"10 heads -> programs": Substitute(ProgramPatterns(library, best_fits))(heads[:10], story),
                    "10 heads zeroed": Prune()(heads[10:], story)}
    with make_hf_backend("gpt2") as paper:
        for name, r in replacements.items():
            tl = backend.logits(story, r.patterns, r.zero_heads).logits
            theirs = paper.logits(story, r.patterns, r.zero_heads).logits
            print(f"[check] TL vs paper's attention code, {name}: max |logit diff| {(tl - theirs).abs().max():.1e}")


def select(backend, library, quick):
    stories = load_tinystories(1000)[: 50 if quick else 1000]
    ours = select_best_programs(backend.model_id, library, stories, max_tokens=64) #64 is kinda bug in the paper code (see the docstring of it)
    ours.to_csv(OUT / "best_fits.csv", index=False)

    paper = pd.read_csv(PAPER / "best_fits_gpt2_v2.csv")
    merged = ours.merge(paper, on=["layer", "head"], suffixes=("", "_paper"))
    same = (merged.best_program == merged.best_program_paper).sum()
    diff = (merged.best_iou - merged.best_iou_paper).abs()
    print(f"\n[select] same best program as paper: {same}/{len(merged)} heads, "
          f"|IoU diff| max {diff.max():.4f}, mean {diff.mean():.4f}")


def iou(backend, library, quick):
    best_fits = load_best_fits(OUT / "best_fits.csv")
    stories = iou_comparison_stories(3 if quick else 100)
    ours = iou_comparison.compare(backend.model_id, library, best_fits, stories)
    ours.to_csv(OUT / "iou_comparison.csv", index=False)

    print(f"\n[iou] median IoU per head (%), {len(stories)} stories")
    print(f"{'condition':15s} {'ours':>6s} {'paper':>6s}")
    for c in iou_comparison.CONDITIONS:
        print(f"{c:15s} {ours[c].median() * 100:6.1f} {PAPER_FIG3_MEDIANS[c]:6.1f}")


def sweep(backend, library, quick):
    best_fits = load_best_fits(OUT / "best_fits.csv")  # ordered by IoU, best first
    heads = list(best_fits)[: 6 if quick else None]
    measure = PerplexityIncrease(backend, perplexity_eval_stories(2 if quick else 5))
    print(f"\n[sweep] perplexity increase (%), {len(measure.stories)} stories")
    _sweep_and_compare("chosen", Substitute(ProgramPatterns(library, best_fits)), heads, measure, "chosen")
    _sweep_and_compare("pruning", Prune(), heads, measure, "zero_iou")


def baseline_sweeps(backend, library, quick):
    """Same order as sweep (best fits by IoU), but other patterns go into the heads."""
    best_fits = load_best_fits(OUT / "best_fits.csv")
    heads = list(best_fits)[: 6 if quick else None]
    measure = PerplexityIncrease(backend, perplexity_eval_stories(2 if quick else 5))
    tok = backend.tokenizer
    print(f"\n[baselines] perplexity increase (%), {len(measure.stories)} stories")
    _sweep_and_compare("lower_diagonal", Substitute(BaselinePatterns(tok, baselines.lower_diagonal)), heads, measure, "structural_uniform")
    _sweep_and_compare("true_random", Substitute(BaselinePatterns(tok, baselines.true_random)), heads, measure, "true_random")
    _sweep_and_compare("random_program", Substitute(ProgramPatterns(library, random_assignment(library, heads))), heads, measure, "random_program")
    _sweep_and_compare("first_token", Substitute(BaselinePatterns(tok, baselines.first_token)), heads, measure)
    _sweep_and_compare("intended", Substitute(ProgramPatterns(library, intended_programs(library))), heads, measure)


def _sweep_and_compare(name, replacer, heads, measure, paper_condition=None):
    """Run one sweep, save it, and compare with the paper's ppl_sweep_gpt2_<paper_condition>_v2.csv if it has one."""
    ours = run_sweep(heads, replacer, measure, ks=range(1, len(heads) + 1))
    ours.to_csv(OUT / f"ppl_sweep_{name}.csv", index=False)
    if paper_condition is None:
        print(f"{name:15s} k={len(heads)}: {ours.increase.iloc[-1]:.1f}   (no paper version)")
        return
    paper = pd.read_csv(PAPER / f"ppl_sweep_gpt2_{paper_condition}_v2.csv")
    merged = ours.merge(paper, on="k", suffixes=("", "_paper"))
    diff = (merged.increase - merged.increase_paper).abs()
    at = {k: merged.set_index("k").loc[k] for k in (36, 72, 108, 144) if k in set(merged.k)}
    checkpoints = ", ".join(f"k={k}: {r.increase:.1f} vs {r.increase_paper:.1f}" for k, r in at.items())
    print(f"{name:15s} max |diff| {diff.max():.3f} pp over {len(merged)} steps   {checkpoints}")


def zero_check(backend, library, quick):
    heads = list(load_best_fits(OUT / "best_fits.csv"))[: 6 if quick else None]
    measure = PerplexityIncrease(backend, perplexity_eval_stories(5 if quick else 50))
    replacers = {"pruning": Prune(), "first_token": Substitute(BaselinePatterns(backend.tokenizer, baselines.first_token))}
    print(f"\n[zero_check] perplexity increase (%), {len(measure.stories)} stories")
    for name, replacer in replacers.items():
        ours = run_sweep(heads, replacer, measure, ks=range(1, len(heads) + 1))
        ours.to_csv(OUT / f"ppl_sweep_{name}_{len(measure.stories)}stories.csv", index=False)
        print(f"{name:12s} " + ", ".join(f"k={k}: {v:.1f}" for k, v in zip(ours.k, ours.increase) if k in (2, 4, 12, 13, 18)))


def repeated(backend, library, quick):
    best_fits = load_best_fits(OUT / "best_fits.csv")
    heads = list(best_fits)
    ks = [0, 1, 2] if quick else [0, 1, 2, 3, 4, 5, 10, 20, 36, 72, 144]
    tinystories = PerplexityIncrease(backend, perplexity_eval_stories(2 if quick else 5))
    copies = ContinuationEval(backend, repeated_stories(3 if quick else 50))
    replacers = {"chosen": Substitute(ProgramPatterns(library, best_fits)), "pruning": Prune(),
                 "first_token": Substitute(BaselinePatterns(backend.tokenizer, baselines.first_token))}

    tables = []
    for name, replacer in replacers.items():
        ts = run_sweep(heads, replacer, tinystories, ks)[["k", "increase"]].rename(columns={"increase": "tinystories_increase"})
        rep = run_sweep(heads, replacer, copies, ks).rename(columns={"increase": "repeated_increase", "accuracy": "copy_accuracy"})
        tables.append(ts.merge(rep, on="k").assign(condition=name))
    ours = pd.concat(tables)[["condition", "k", "tinystories_increase", "repeated_increase", "copy_accuracy"]]
    ours.to_csv(OUT / "repeated.csv", index=False)

    print(f"\n[repeated] {len(tinystories.stories)} TinyStories, {len(copies.items)} repeated stories (2nd copy scored)")
    print(f"{'condition':12s} {'k':>4s} {'TinyStories':>12s} {'repeated':>10s} {'copy acc':>9s}")
    for r in ours.itertuples():
        print(f"{r.condition:12s} {r.k:4d} {r.tinystories_increase:+11.1f}% {r.repeated_increase:+9.1f}% {r.copy_accuracy:9.3f}")


def induction(backend, library, quick):
    """Would a correct program for the induction heads fix copying, and what does it do on normal eval"""
    best_fits = load_best_fits(OUT / "best_fits.csv")
    heads = list(best_fits)
    ks = [0, 1, 2] if quick else [0, 1, 2, 3, 4, 5, 10, 20, 36, 72, 144]
    tinystories = PerplexityIncrease(backend, perplexity_eval_stories(2 if quick else 5))
    copies = ContinuationEval(backend, repeated_stories(3 if quick else 50))
    best = ProgramPatterns(library, best_fits)
    replacers = {"chosen": Substitute(best),
                 "chosen_with_induction": Substitute(Override(best, known_heads.INDUCTION, InductionPatterns(backend.tokenizer)))}

    tables = []
    for name, replacer in replacers.items():
        ts = run_sweep(heads, replacer, tinystories, ks)[["k", "increase"]].rename(columns={"increase": "tinystories_increase"})
        rep = run_sweep(heads, replacer, copies, ks).rename(columns={"increase": "repeated_increase", "accuracy": "copy_accuracy"})
        tables.append(ts.merge(rep, on="k").assign(condition=name))
    ours = pd.concat(tables)[["condition", "k", "tinystories_increase", "repeated_increase", "copy_accuracy"]]
    ours.to_csv(OUT / "induction.csv", index=False)

    print(f"\n[induction] {len(tinystories.stories)} TinyStories, {len(copies.items)} repeated stories (2nd copy scored)")
    print(f"{'condition':22s} {'k':>4s} {'TinyStories':>12s} {'repeated':>10s} {'copy acc':>9s}")
    for r in ours.itertuples():
        print(f"{r.condition:22s} {r.k:4d} {r.tinystories_increase:+11.1f}% {r.repeated_increase:+9.1f}% {r.copy_accuracy:9.3f}")


def benchmarks(backend, library, quick):
    best_fits = load_best_fits(OUT / "best_fits.csv")  # ordered by IoU, best first
    heads = list(best_fits)
    levels = LEVELS[:1] if quick else LEVELS
    pct = {int(len(heads) * p): round(p * 100) for p in levels}  # k -> % of heads; int() rounds down like the paper
    measure = Accuracy(backend, {name: load(5 if quick else 200) for name, load in BENCHMARKS.items()})
    replacers = {"chosen": Substitute(ProgramPatterns(library, best_fits)), "zero": Prune()}

    rows = [{"condition": "baseline", "pct": 0, "k": 0, **measure(Prune(), [])}]
    for name, replacer in replacers.items():
        for row in run_sweep(heads, replacer, measure, ks=list(pct)).to_dict("records"):
            rows.append({"condition": name, "pct": pct[row["k"]], **row})
    ours = pd.DataFrame(rows)
    ours.to_csv(OUT / "benchmarks.csv", index=False)

    paper = pd.read_csv(PAPER / "downstream_results_v2.csv").query("model == 'gpt2' and seed == 0")
    merged = ours.merge(paper, left_on=["condition", "pct"], right_on=["condition", "replacement_pct"],
                        suffixes=("", "_paper"))
    names = list(BENCHMARKS)
    print(f"\n[benchmarks] accuracy, {len(measure.benchmarks[names[0]])} questions per benchmark")
    for r in merged.to_dict("records"):  # not itertuples: it renames columns like "ARC-Easy"
        diffs = [abs(r[n] - r[f"{n}_paper"]) for n in names]
        exact = sum(d < 1e-9 for d in diffs)
        print(f"{r['condition']:8s} {r['pct']:3d}%  same as paper {exact}/{len(names)}, max |diff| {max(diffs):.3f}")


def viewer(backend, library, quick):
    n = 1 if quick else 2
    texts = {f"repeated {i}": pair for i, pair in enumerate(repeated_stories(n))}
    texts |= {f"TinyStories {i}": (story, None) for i, story in enumerate(perplexity_eval_stories(n))}
    texts |= {f"IOI {i}": (p.context, p.io) for i, p in enumerate(split(n)["train"])}  # boundary marks the IO
    sources = {"gpt2": RealAttention(backend),
               "best": ProgramPatterns(library, load_best_fits(OUT / "best_fits.csv")),
               "intended": ProgramPatterns(library, intended_programs(library)),
               "induction program": InductionPatterns(backend.tokenizer)}
    heads = known_heads.roles()
    if quick:
        heads = dict(list(heads.items())[:5])
    path = OUT / "viewer.html"
    write_viewer(path, texts, sources, heads, backend.tokenizer)
    print(f"\n[viewer] {len(texts)} texts, {len(sources)} sources, {len(heads)} heads -> {path} ({path.stat().st_size / 1e6:.1f} MB)")


def draw(backend, library, quick):
    figures.figure3(OUT)
    figures.figure5a(OUT, PAPER)
    figures.figure_baselines(OUT)
    figures.figure6(OUT, PAPER)
    figures.figure_zero_check(OUT)
    figures.figure_repeated(OUT)
    figures.figure_induction(OUT)
    print(f"\n[figures] figure3_iou.png, figure5a_sweep.png, figure_baselines.png, figure6_benchmarks.png, figure_zero_check.png, figure_repeated.png, figure_induction.png in {OUT}")


STEPS = {"check": check, "select": select, "iou": iou, "sweep": sweep, "baselines": baseline_sweeps,
         "zero_check": zero_check, "repeated": repeated, "induction": induction, "benchmarks": benchmarks, "viewer": viewer, "figures": draw}


def main(steps, quick, library_run=None):
    global OUT  # steps read and write OUT: out/reproduction/<library>/
    backend = make_tl_backend("gpt2")
    if library_run is None:
        programs = load_programs(DATA / "gpt2_programs.py")
        OUT = OUT / "reproduction" / "paper"
        OUT.mkdir(parents=True, exist_ok=True)
    else:
        run_dir = OUT / "libraries" / library_run
        programs = load_run(run_dir, backend.model_id)
        OUT = OUT / "reproduction" / library_run
        OUT.mkdir(parents=True, exist_ok=True)
        if not (OUT / "best_fits.csv").exists():  # start from the run's own programs (synthesis writes them)
            shutil.copy(run_dir / "best_fits.csv", OUT / "best_fits.csv")
    log_run(OUT, {"command": "paper", "steps": steps, "quick": quick, "library": library_run or "paper"})
    library = ProgramLibrary(programs, backend.tokenizer)
    for step in steps:
        STEPS[step](backend, library, quick)
    if library.failures:
        print("\nprogram runs that crashed:", dict(library.failures))


def cli(argv):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    args = [a for a in argv if a != "--quick"]
    library_run = None
    if "--library" in args:
        i = args.index("--library")
        library_run = args[i + 1]
        del args[i:i + 2]
    main(args or list(STEPS), quick="--quick" in argv, library_run=library_run)


if __name__ == "__main__":
    cli(sys.argv[1:])
