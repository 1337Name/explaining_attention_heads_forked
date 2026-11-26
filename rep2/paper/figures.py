"""
The reproduction's figures (paper v3 Figures 3, 5a, 6 and our checks: baselines, zero check, repeated stories,
induction program). python -m rep2.run paper figures draws them all into out/reproduction/<library>/.

Usage:  python -m rep2.paper.figures <out dir> <paper results dir>   (paper results: rep2/data)
  out dir:            iou_comparison.csv, ppl_sweep_chosen.csv, ppl_sweep_pruning.csv
  paper results dir:  ppl_sweep_gpt2_chosen_v2.csv, ppl_sweep_gpt2_zero_iou_v2.csv
Writes figure3_iou.png and figure5a_sweep.png into the out dir.
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..report.figures import BLUE, GRID, INK, MUTED, ORANGE, style

N_HEADS = 144  # GPT-2


def figure3(out: Path) -> None:
    """Box per condition: one mean IoU per head (%), in the paper's order."""
    df = pd.read_csv(out / "iou_comparison.csv")
    conditions = ["random_token", "true_random", "lower_diagonal", "intended", "best"]
    labels = ["Random\nToken", "True Random\nAttention", "Lower\nDiagonal", "Intended\nProgram", "Best\nProgram"]
    data = [df[c].dropna() * 100 for c in conditions]
    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=150)
    boxes = ax.boxplot(data, widths=0.55, patch_artist=True, showfliers=True,
                       medianprops=dict(color=INK, linewidth=1.5), whiskerprops=dict(color=MUTED),
                       capprops=dict(color=MUTED), flierprops=dict(marker="o", markersize=2.5, markeredgecolor=MUTED))
    for i, box in enumerate(boxes["boxes"]):  # baselines quiet, programs in the accent
        box.set(facecolor=BLUE if i >= 3 else "#d9d8d2", edgecolor=MUTED, linewidth=0.8)
    for i, d in enumerate(data, 1):
        ax.text(i + 0.32, d.median(), f"{d.median():.0f}", va="center", fontsize=8, color=INK)
    ax.set_xticks(range(1, 6), labels, fontsize=9)
    ax.set_ylim(0, 100)
    ax.set_ylabel("IoU with real attention (%)", color=INK)
    ax.set_title("GPT-2: programs vs. baselines (one point per head)", color=INK, fontsize=11, loc="left")
    style(ax)
    fig.tight_layout()
    fig.savefig(out / "figure3_iou.png")


def figure5a(out: Path, paper: Path) -> None:
    """Perplexity increase vs. % heads replaced: ours solid, the paper's committed numbers dashed."""
    curves = [("Chosen program", BLUE, "ppl_sweep_chosen.csv", "ppl_sweep_gpt2_chosen_v2.csv"),
              ("Pruning (IoU order)", ORANGE, "ppl_sweep_pruning.csv", "ppl_sweep_gpt2_zero_iou_v2.csv")]
    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=150)
    for name, color, ours, theirs in curves:
        o, p = pd.read_csv(out / ours), pd.read_csv(paper / theirs)
        ax.plot(p.k / N_HEADS * 100, p.increase, color=color, linewidth=2, linestyle=(0, (4, 3)), alpha=0.55, label=f"{name}, paper")
        ax.plot(o.k / N_HEADS * 100, o.increase, color=color, linewidth=1.2, label=f"{name}, reproduction")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 400)  # the paper's axis; pruning continues to ~2400% at 100%
    ax.set_xlabel("Heads replaced (%)", color=INK)
    ax.set_ylabel("Perplexity increase (%)", color=INK)
    ax.set_title("GPT-2: head replacement vs. perplexity (5 TinyStories)", color=INK, fontsize=11, loc="left")
    ax.legend(frameon=False, fontsize=8, labelcolor=INK)
    style(ax)
    fig.tight_layout()
    fig.savefig(out / "figure5a_sweep.png")


# one color per condition, the same in every figure (palette slots 1-7, colorblind-checked)
CONDITION_STYLE = {
    "chosen": ("Best program (chosen)", BLUE),
    "pruning": ("Zero (pruning)", ORANGE),
    "intended": ("Intended program", "#1baf7a"),
    "random_program": ("Random program", "#eda100"),
    "lower_diagonal": ("Lower diagonal", "#e87ba4"),
    "true_random": ("True random", "#008300"),
    "first_token": ("First token", "#6250d6"),
    "chosen_with_induction": ("Best, induction heads: induction program", "#e34948"),
}


def figure_baselines(out: Path) -> None:
    """All sweep conditions on a log axis (most baselines blow far past Fig 5a's 0-400%): left the
    program conditions, right the pattern baselines, chosen and zero in both for reference."""
    panels = [("Programs", ["chosen", "intended", "random_program", "pruning"]),
              ("Pattern baselines", ["chosen", "lower_diagonal", "true_random", "first_token", "pruning"])]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), dpi=150, sharey=True)
    for ax, (title, conditions) in zip(axes, panels):
        ends = {}
        for c in conditions:
            label, color = CONDITION_STYLE[c]
            d = pd.read_csv(out / f"ppl_sweep_{c}.csv")
            x, y = _positive(d.k / N_HEADS * 100, d.increase)
            ax.plot(x, y, color=color, linewidth=1.6, label=label)
            ends[label] = y.iloc[-1]
        for label, y_end in _spread_log(ends, min_gap=0.22).items():  # all ends are > 100%, so log spacing fits
            ax.annotate(label, (100, y_end), xytext=(4, 0), textcoords="offset points",
                        va="center", fontsize=7.5, color=INK, annotation_clip=False)
        ax.set_yscale("log")
        ax.set_xlim(0, 100)
        ax.set_xlabel("Heads replaced (%), in IoU order", color=INK)
        ax.set_title(title, color=INK, fontsize=10, loc="left")
        style(ax)
    axes[0].set_ylabel("Perplexity increase (%), log scale", color=INK)
    shown = [c for c in CONDITION_STYLE if c != "chosen_with_induction"]
    handles = [plt.Line2D([], [], color=CONDITION_STYLE[c][1], linewidth=1.6) for c in shown]
    fig.legend(handles, [CONDITION_STYLE[c][0] for c in shown], frameon=False, fontsize=8,
               labelcolor=INK, ncol=7, loc="lower center")
    fig.suptitle("GPT-2: what goes into the replaced heads (5 TinyStories)", color=INK, fontsize=11, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.06, 1, 1), w_pad=8)
    fig.savefig(out / "figure_baselines.png")


def _positive(x, y):
    """Points a log axis can show: k=0 (the unmodified model) is 0% by definition, and a few early steps are ~0."""
    keep = y > 0
    return x[keep], y[keep]


def _spread_log(ends, min_gap):
    """End-of-line label positions on a log axis, pushed apart to at least min_gap decades."""
    placed, last = {}, None
    for label, y in sorted(ends.items(), key=lambda item: item[1]):
        log_y = np.log10(y) if last is None else max(np.log10(y), last + min_gap)
        placed[label], last = 10 ** log_y, log_y
    return placed


BENCHMARK_CHANCE = {"HellaSwag": 1 / 4, "PIQA": 1 / 2, "SciQ": 1 / 4, "ARC-Easy": 1 / 4, "Social IQA": 1 / 3, "COPA": 1 / 2}


def figure6(out: Path, paper: Path) -> None:
    """Paper Fig 6: benchmark accuracy vs. % heads replaced, chosen vs. zero. Lines are ours, open
    circles the paper's committed values; the unmodified model is the 0% point of both lines."""
    ours = pd.read_csv(out / "benchmarks.csv")
    theirs = pd.read_csv(paper / "downstream_results_v2.csv").query("model == 'gpt2' and seed == 0")
    base_ours = ours[ours.condition == "baseline"]
    base_theirs = theirs[theirs.condition == "baseline"]
    conditions = [("chosen", "chosen", "Best program (chosen)", BLUE), ("zero", "zero", "Zero (pruning)", ORANGE)]
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.2), dpi=150, sharex=True)
    for ax, name in zip(axes.flat, BENCHMARK_CHANCE):
        for ours_c, paper_c, label, color in conditions:
            o = pd.concat([base_ours, ours[ours.condition == ours_c]])
            p = pd.concat([base_theirs, theirs[theirs.condition == paper_c]])
            ax.plot(o.pct, o[name], color=color, linewidth=1.6, marker="o", markersize=3.5, label=f"{label}, reproduction")
            ax.plot(p.replacement_pct, p[name], linestyle="none", marker="o", markersize=8, markerfacecolor="none",
                    markeredgecolor=color, markeredgewidth=1.0, alpha=0.8, label=f"{label}, paper")
        ax.axhline(BENCHMARK_CHANCE[name], color=MUTED, linewidth=1, linestyle=(0, (2, 2)))
        ax.text(0, BENCHMARK_CHANCE[name], "chance", ha="left", va="top", fontsize=7, color=MUTED)
        ax.set_title(name, color=INK, fontsize=10, loc="left")
        ax.set_ylim(0, 0.8)
        style(ax)
    for ax in axes[1]:
        ax.set_xlabel("Heads replaced (%)", color=INK)
    for ax in axes[:, 0]:
        ax.set_ylabel("Accuracy", color=INK)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=8, labelcolor=INK, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 0.955))
    fig.suptitle("GPT-2: benchmark accuracy as heads are replaced (200 questions each, COPA 100)",
                 color=INK, fontsize=11, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(out / "figure6_benchmarks.png")



def figure_zero_check(out: Path) -> None:
    """Zero vs. first-token in the top heads, on the paper's 5 stories and on 50: is the pruning bump real?"""
    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=150)
    for c in ("pruning", "first_token"):
        label, color = CONDITION_STYLE[c]
        five, fifty = pd.read_csv(out / f"ppl_sweep_{c}.csv"), pd.read_csv(out / f"ppl_sweep_{c}_50stories.csv")
        ax.plot(five.k, five.increase, color=color, linewidth=1, linestyle=(0, (3, 2)), alpha=0.7, label=f"{label}, 5 stories (paper)")
        ax.plot(fifty.k, fifty.increase, color=color, linewidth=1.8, label=f"{label}, 50 stories")
    ax.set_xlim(0, 40)
    ax.set_ylim(-5, 160)  # first 40 heads only; first-token jumps to ~4000% after head 35
    ax.set_xlabel("Heads replaced (first 40, IoU order)", color=INK)
    ax.set_ylabel("Perplexity increase (%)", color=INK)
    ax.set_title("GPT-2: zeroing vs. first-token pattern in the top heads", color=INK, fontsize=11, loc="left")
    ax.legend(frameon=False, fontsize=8, labelcolor=INK)
    style(ax)
    fig.tight_layout()
    fig.savefig(out / "figure_zero_check.png")



def figure_repeated(out: Path) -> None:
    """Repeated stories: copy accuracy on the 2nd copy (left) and perplexity increase on TinyStories vs.
    the 2nd copy (right) as heads are replaced in the paper's IoU order. Steps 1-4 are four of GPT-2's
    five known induction heads (L7H2, L5H1, L6H9, L7H10)."""
    d = pd.read_csv(out / "repeated.csv")
    ks = sorted(d.k.unique())
    pos = {k: i for i, k in enumerate(ks)}  # uneven k steps -> evenly spaced positions, so k = 1..5 stay readable
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.2), dpi=150)
    for ax in (left, right):
        ax.axvspan(pos[1] - 0.4, pos[4] + 0.4, color=GRID, alpha=0.6, linewidth=0)
        ax.set_xticks(range(len(ks)), [str(k) for k in ks])
        ax.set_xlabel("Heads replaced (k, IoU order; shaded: induction heads 7.2, 5.1, 6.9, 7.10)", color=INK, fontsize=8.5)
    for c in ("chosen", "first_token", "pruning"):
        label, color = CONDITION_STYLE[c]
        r = d[d.condition == c]
        left.plot([pos[k] for k in r.k], r.copy_accuracy, color=color, linewidth=1.6, marker="o", markersize=3.5,
                  label=label, linestyle=(0, (4, 2)) if c == "first_token" else "-")  # dashed: it lies on top of chosen
    left.set_ylim(0, 1)
    unmodified = d[d.k == 0].copy_accuracy.iloc[0]
    left.axhline(unmodified, color=INK, linewidth=1, linestyle=(0, (1, 2)))
    left.text(len(ks) - 1, unmodified + 0.015, f"unmodified model ({unmodified:.2f})", ha="right", fontsize=7.5, color=INK)
    left.set_ylabel("Next-token accuracy on the 2nd copy", color=INK)
    left.set_title("Copying a repeated story (50 stories)", color=INK, fontsize=10, loc="left")
    left.legend(frameon=False, fontsize=8, labelcolor=INK, loc="lower left")

    r = d[(d.condition == "chosen") & (d.k > 0)]  # k=0 is 0% by definition; a log axis can't show it
    right.plot([pos[k] for k in r.k], r.tinystories_increase, color=MUTED, linewidth=1.6, marker="s",
               markersize=3.5, linestyle=(0, (4, 2)), label="TinyStories (the paper's eval)")  # own color: same-color dashes read as solid in the legend
    right.plot([pos[k] for k in r.k], r.repeated_increase, color=BLUE, linewidth=1.6, marker="o",
               markersize=3.5, label="2nd copy of a repeated story")
    right.set_yscale("log")
    right.set_ylabel("Perplexity increase (%), log scale", color=INK)
    right.set_title("Best programs (chosen): same heads, two kinds of text", color=INK, fontsize=10, loc="left")
    right.legend(frameon=False, fontsize=8, labelcolor=INK, loc="upper left", handlelength=3.5)
    for ax in (left, right):
        style(ax)
    fig.tight_layout()
    fig.savefig(out / "figure_repeated.png")



def figure_induction(out: Path) -> None:
    """Perplexity increase on TinyStories (left) and on the 2nd copy of repeated stories (right): best
    programs vs. best programs with an induction program in GPT-2's known induction heads."""
    d = pd.read_csv(out / "induction.csv")
    d = d[d.k > 0]  # k=0 is the unmodified model, 0% by definition; a log axis can't show it
    ks = sorted(d.k.unique())
    pos = {k: i for i, k in enumerate(ks)}
    panels = [("tinystories_increase", "TinyStories (the paper's eval)"), ("repeated_increase", "2nd copy of a repeated story")]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), dpi=150, sharey=True)
    for ax, (column, title) in zip(axes, panels):
        ax.axvspan(pos[1] - 0.4, pos[4] + 0.4, color=GRID, alpha=0.6, linewidth=0)
        for c in ("chosen", "chosen_with_induction"):
            label, color = CONDITION_STYLE[c]
            r = d[d.condition == c]
            ax.plot([pos[k] for k in r.k], r[column], color=color, linewidth=1.6, marker="o", markersize=3.5, label=label)
        ax.set_yscale("log")
        ax.set_xticks(range(len(ks)), [str(k) for k in ks])
        ax.set_xlabel("Heads replaced (k, IoU order; shaded: induction heads 7.2, 5.1, 6.9, 7.10)", color=INK, fontsize=8.5)
        ax.set_title(title, color=INK, fontsize=10, loc="left")
        style(ax)
    axes[0].set_ylabel("Perplexity increase (%), log scale", color=INK)
    axes[0].legend(frameon=False, fontsize=8, labelcolor=INK, loc="upper left")
    fig.tight_layout()
    fig.savefig(out / "figure_induction.png")


def main():
    out, paper = Path(sys.argv[1]), Path(sys.argv[2])
    figure3(out)
    figure5a(out, paper)
    print("wrote", out / "figure3_iou.png", "and", out / "figure5a_sweep.png")


if __name__ == "__main__":
    main()
