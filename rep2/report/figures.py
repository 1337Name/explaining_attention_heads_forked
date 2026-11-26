"""Figures of the results, and the plot style every figure shares (paper/figures.py uses it too).

figure_ioi_roles, figure_standing: IOI, read out/evaluation/ioi_gpt2/<source>.csv (python -m rep2.run evaluate ioi_gpt2 ...)
and write their png there. From the repo root:
  venv/bin/python -c "from pathlib import Path; from rep2.report import figures; figures.figure_ioi_roles(Path('rep2/out'))"
  venv/bin/python -c "from pathlib import Path; from rep2.report import figures; figures.figure_standing(Path('rep2/out'))"
figure_et_roles, figure_et_standing, figure_et_per_head, figure_et_oracle_rows: entity tracking on LLaMA-7B, read
out/evaluation/entity_tracking_llama7b/ (evaluate, experiments/et_per_head.py, experiments/et_oracle_rows.py) and write
their png there. figures.entity_tracking(Path('rep2/out')) makes all four.
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BLUE, ORANGE = "#2a78d6", "#eb6834"  # categorical slots 1-2, colorblind-checked
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3dd"


def style(ax):
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK)


IOI_EVAL = "evaluation/ioi_gpt2"  # rep2.run evaluate ioi_gpt2 ... writes one csv per source here
IOI_SOURCES = [  # (label, source evaluated, marker, filled color or None for hollow)
    ("Paper library (TinyStories)", "paper_best_fit", "o", None),
    ("Our library, full (TinyStories)", "full_best_fit", "s", MUTED),
    ("ioi_r6 (IOI, paper prompts)", "ioi_r6", "D", BLUE),
    ("ioi_contrast_r6 (IOI pairs, contrast prompts)", "ioi_contrast_r6", "^", ORANGE),
]


def figure_ioi_roles(out: Path) -> None:
    """IOI % correct (test prompts where logit(IO) > logit(S)) when one role's heads, or the whole circuit, are
    replaced by each library's best program: one row per role, one marker per library."""
    fig, ax = plt.subplots(figsize=(8, 4.6), dpi=150)
    roles = None
    for i, (label, source, marker, color) in enumerate(IOI_SOURCES):
        d = pd.read_csv(out / IOI_EVAL / f"{source}.csv").rename(columns={"group": "role"})
        roles = roles or list(d.role)
        correct = d.set_index("role").accuracy.reindex(roles) * 100
        y = np.arange(len(roles)) + (i - 1.5) * 0.15
        ax.scatter(correct, y, marker=marker, s=34, label=label, zorder=3, linewidths=1.2,
                   facecolors=color if color else "white", edgecolors=color if color else INK)
    ax.axvline(100, color=INK, linewidth=0.9)
    ax.axvline(50, color=MUTED, linewidth=0.8, linestyle="--")
    ax.text(100, -0.9, "unmodified ", color=INK, fontsize=8, va="center", ha="right")
    ax.text(50, -0.9, " chance", color=MUTED, fontsize=8, va="center")
    heads = d.set_index("role").heads.reindex(roles)
    ax.set_yticks(range(len(roles)), [f"{r} ({h})" for r, h in zip(roles, heads)])
    ax.set_ylim(len(roles) - 0.5, -1.3)
    ax.set_xlim(0, 104)
    ax.set_xlabel("IOI % correct (IO above S), 100 test prompts", color=INK)
    ax.set_title("Replacing each role's heads by programs (heads replaced in brackets)", color=INK, fontsize=10, loc="left")
    style(ax)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.grid(axis="y", visible=False)
    ax.axhline(len(roles) - 1.5, color=GRID, linewidth=1.2)  # the whole circuit is not a role: set it apart
    ax.legend(frameon=False, fontsize=8, labelcolor=INK, loc="upper center", bbox_to_anchor=(0.4, -0.13), ncol=2)
    fig.tight_layout()
    fig.savefig(out / IOI_EVAL / "figure_ioi_roles.png")


STANDING_ROWS = [  # (source evaluated, label, bar color): the 28 IOI circuit heads replaced by each source
    ("unmodified", "Unmodified GPT-2", GRID),
    ("zero", "Zero ablation", GRID),
    ("first_token", "First-token baseline", GRID),
    ("paper_best_fit", "Paper programs (TinyStories)", MUTED),
    ("full_best_fit", "Our programs (TinyStories)", MUTED),
    ("ioi_r6", "IOI programs, paper prompts", BLUE),
    ("ioi_contrast_r6", "IOI programs, contrast prompts", ORANGE),
]


def figure_standing(out: Path) -> None:
    """The whole IOI circuit (28 heads) replaced by each source: IOI % correct and raw logit diff (100 test prompts),
    and what the same replacement does to TinyStories perplexity (20 eval stories). Reads each source's circuit row
    (rep2.run evaluate ioi_gpt2 ... --also tinystories_gpt2)."""
    rows = [r for r, _, _ in STANDING_ROWS]
    d = pd.DataFrame([pd.read_csv(out / IOI_EVAL / f"{r}.csv").query("group == 'circuit'").iloc[0] for r in rows]).set_index("source")
    d["accuracy"] = d["accuracy"] * 100
    panels = [("accuracy", "IOI: % correct (IO above S)", 50, "chance"),
              ("logit_diff", "IOI: logit diff", 0, "IO = S"),
              ("tinystories_gpt2 increase", "TinyStories: perplexity increase (%)", None, None)]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4), dpi=150, sharey=True)
    y = np.arange(len(rows))
    for ax, (column, title, ref, ref_label) in zip(axes, panels):
        values = d[column].reindex(rows)
        ax.barh(y, values, color=[c for _, _, c in STANDING_ROWS], height=0.62, zorder=2)
        span = values.max() - min(values.min(), 0)
        for yi, v in zip(y, values):
            ax.text(max(v, 0) + 0.015 * span, yi, f"{v:.2f}" if column == "logit_diff" else f"{v:.0f}",
                    va="center", ha="left", fontsize=8, color=INK)  # negative bars: label right of 0, clear of the axis
        ax.axvline(0, color=MUTED, linewidth=0.8)
        if ref:
            ax.axvline(ref, color=MUTED, linewidth=0.8, linestyle="--")
            ax.text(ref, -0.75, f" {ref_label}", color=MUTED, fontsize=8, va="center")
        ax.set_title(title, color=INK, fontsize=10, loc="left")
        style(ax)
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        ax.margins(x=0.15)
    axes[0].set_xlim(0, 112)
    axes[0].set_yticks(y, [label for _, label, _ in STANDING_ROWS])
    axes[0].set_ylim(len(rows) - 0.5, -1.1)
    fig.tight_layout()
    fig.savefig(out / IOI_EVAL / "figure_standing.png")


ET_EVAL = "evaluation/entity_tracking_llama7b"  # rep2.run evaluate entity_tracking_llama7b ... and experiments/et_*.py
ET_PROGRAMS = "et_contrast_r6"
ET_SOURCES = [  # (label, source evaluated, marker, filled color or None for hollow): the circuit heads replaced by each
    ("Zero ablation", "zero", "o", None),
    ("First-token baseline", "first_token", "s", MUTED),
    ("Programs (contrast prompts, pairs)", ET_PROGRAMS, "^", ORANGE),
]


def _et_csv(out, source):
    return pd.read_csv(out / ET_EVAL / f"{source}.csv").set_index("group")


def figure_et_roles(out: Path) -> None:
    """Entity tracking % correct (500 test prompts, answer = top-1 over the vocabulary) when one role's heads, or the
    whole circuit, are replaced at every position: one row per role, one marker per source."""
    unmodified = _et_csv(out, "unmodified").loc["circuit", "accuracy"] * 100
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=150)
    roles = list(_et_csv(out, ET_PROGRAMS).index)
    for i, (label, source, marker, color) in enumerate(ET_SOURCES):
        d = _et_csv(out, source)
        y = np.arange(len(roles)) + (i - 1) * 0.18
        ax.scatter(d.accuracy.reindex(roles) * 100, y, marker=marker, s=40, label=label, zorder=3, linewidths=1.2,
                   facecolors=color if color else "white", edgecolors=color if color else INK)
    ax.axvline(unmodified, color=INK, linewidth=0.9)
    ax.text(unmodified, -0.9, f"unmodified {unmodified:.0f} ", color=INK, fontsize=8, va="center", ha="right")
    heads = _et_csv(out, ET_PROGRAMS).heads.reindex(roles)
    ax.set_yticks(range(len(roles)), [f"{r} ({h})" for r, h in zip(roles, heads)])
    ax.set_ylim(len(roles) - 0.5, -1.3)
    ax.set_xlim(-2, 100)
    ax.set_xlabel("Entity tracking % correct (top-1 = right object), 500 test prompts", color=INK)
    ax.set_title("LLaMA-7B: replacing each role's heads at every position (heads in brackets)", color=INK,
                 fontsize=10, loc="left")
    style(ax)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.grid(axis="y", visible=False)
    ax.axhline(len(roles) - 1.5, color=GRID, linewidth=1.2)  # the whole circuit is not a role: set it apart
    ax.legend(frameon=False, fontsize=8, labelcolor=INK, loc="upper center", bbox_to_anchor=(0.45, -0.14), ncol=3)
    fig.tight_layout()
    fig.savefig(out / ET_EVAL / "figure_et_roles.png")


ET_STANDING_ROWS = [  # (source evaluated, label, bar color): the 67 circuit heads replaced by each source
    ("unmodified", "Unmodified LLaMA-7B", GRID),
    ("zero", "Zero ablation", GRID),
    ("first_token", "First-token baseline", GRID),
    (ET_PROGRAMS, "Programs (contrast prompts, pairs)", ORANGE),
]


def figure_et_standing(out: Path) -> None:
    """The whole entity tracking circuit (67 heads) replaced by each source: % correct, the probability of the right
    object, and the median IoU of the replacing patterns with the real attention (only sources with patterns)."""
    rows = [r for r, _, _ in ET_STANDING_ROWS]
    d = pd.DataFrame([_et_csv(out, r).loc["circuit"] for r in rows], index=rows)
    d["accuracy"] = d["accuracy"] * 100
    iou = "iou entity_tracking_llama7b"
    panels = [("accuracy", "% correct", "{:.0f}"), ("answer_prob", "probability of the right object", "{:.3f}"),
              (iou, "median IoU with the real attention", "{:.2f}")]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.0), dpi=150, sharey=True)
    y = np.arange(len(rows))
    for ax, (column, title, fmt) in zip(axes, panels):
        values = d[column].reindex(rows) if column in d else pd.Series(np.nan, index=rows)
        ax.barh(y, values.fillna(0), color=[c for _, _, c in ET_STANDING_ROWS], height=0.62, zorder=2)
        span = np.nanmax(values)
        for yi, v in zip(y, values):
            ax.text((0 if np.isnan(v) else v) + 0.015 * span, yi, "n/a" if np.isnan(v) else fmt.format(v),
                    va="center", ha="left", fontsize=8, color=MUTED if np.isnan(v) else INK)
        ax.axvline(0, color=MUTED, linewidth=0.8)
        ax.set_title(title, color=INK, fontsize=10, loc="left")
        style(ax)
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        ax.margins(x=0.18)
    axes[0].set_yticks(y, [label for _, label, _ in ET_STANDING_ROWS])
    axes[0].set_ylim(len(rows) - 0.5, -0.6)
    fig.suptitle("LLaMA-7B entity tracking: all 67 circuit heads replaced at every position (500 test prompts)",
                 color=INK, fontsize=10, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out / ET_EVAL / "figure_et_standing.png")


ET_NOISE = 3  # +-percentage points: noise of an accuracy on 200 prompts, ~sqrt(p(1-p)/200)


def figure_et_per_head(out: Path) -> None:
    """Per head outside value_fetcher (experiments/et_per_head.py, first 200 test prompts): the accuracy change when
    only this head is replaced (vs unmodified), and when every circuit head but this one is replaced (vs the whole
    circuit replaced). Sorted by the second: the top is the chokepoint."""
    lines = [json.loads(l) for l in open(out / ET_EVAL / f"per_head_{ET_PROGRAMS}.jsonl")]
    ref = next(e for e in lines if "reference" in e)
    rows = sorted((e for e in lines if "layer" in e), key=lambda e: -e["all_but"])
    only = [(e["only"] - ref["unmodified"]) * 100 for e in rows]
    all_but = [(e["all_but"] - ref["circuit"]) * 100 for e in rows]
    y = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(8, 7.2), dpi=150)
    ax.axvspan(-ET_NOISE, ET_NOISE, color=GRID, alpha=0.6, zorder=0, linewidth=0)
    ax.text(0, -0.7, f"noise ±{ET_NOISE}", color=MUTED, fontsize=8, va="center", ha="center")
    ax.axvline(0, color=MUTED, linewidth=0.8)
    ax.scatter(only, y, marker="o", s=34, zorder=3, facecolors="white", edgecolors=BLUE, linewidths=1.2,
               label=f"only this head replaced (vs unmodified {ref['unmodified'] * 100:.1f})")
    ax.scatter(all_but, y, marker="^", s=40, zorder=3, color=ORANGE,
               label=f"all but this head replaced (vs whole circuit {ref['circuit'] * 100:.1f})")
    ax.set_yticks(y, [f"L{e['layer']}H{e['head']}  {'/'.join(r.replace('_', ' ') for r in e['roles'])}" for e in rows],
                  fontsize=7.5)
    ax.set_ylim(len(rows) - 0.5, -1.2)
    ax.set_xlabel("change in % correct (percentage points), first 200 test prompts", color=INK)
    fig.suptitle("Which head's program holds the circuit back? (27 heads outside value fetcher)", color=INK,
                 fontsize=10, x=0.01, ha="left")
    style(ax)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.grid(axis="y", visible=False)
    ax.legend(frameon=False, fontsize=8, labelcolor=INK, loc="upper center", bbox_to_anchor=(0.4, -0.07), ncol=1)
    fig.tight_layout()
    fig.savefig(out / ET_EVAL / "figure_et_per_head.png")


def figure_et_oracle_rows(out: Path) -> None:
    """The chokepoint L11H23 (experiments/et_oracle_rows.py, first 200 test prompts): % correct when its program's
    last k rows are replaced by the real attention, with only L11H23 replaced and with the whole circuit replaced."""
    r = json.load(open(out / ET_EVAL / f"oracle_rows_{ET_PROGRAMS}.json"))["results"]
    acc = lambda name: r[name]["accuracy"] * 100
    ks = ["program", "last 1 row real", "last 2 rows real", "last 3 rows real"]
    only = [acc("only L11H23 (program)")] + [acc(f"only L11H23, last {k} rows real") for k in (1, 2, 3)]
    circuit = [acc("circuit (programs)")] + [acc(f"circuit, L11H23 last {k} rows real") for k in (1, 2, 3)]
    x = np.arange(len(ks))
    fig, ax = plt.subplots(figsize=(7, 4), dpi=150)
    for values, label, marker, color, real in ((only, "only L11H23 replaced", "o", BLUE, acc("unmodified")),
                                               (circuit, "whole circuit replaced", "^", ORANGE,
                                                acc("circuit, L11H23 fully real"))):
        ax.plot(x, values, color=color, linewidth=2, marker=marker, markersize=7, label=label, zorder=3)
        ax.text(x[-1] + 0.08, values[-1], f"{values[-1]:.1f}", color=INK, fontsize=8, va="center")
        ax.axhline(real, color=color, linewidth=0.9, linestyle="--", zorder=1)
    ax.text(-0.05, acc("unmodified") + 1.2, f"L11H23 real everywhere (= unmodified) {acc('unmodified'):.1f}",
            color=MUTED, fontsize=8)
    ax.text(-0.05, acc("circuit, L11H23 fully real") + 1.2,
            f"circuit with L11H23 real everywhere {acc('circuit, L11H23 fully real'):.1f}", color=MUTED, fontsize=8)
    ax.set_xticks(x, ks)
    ax.set_xlim(-0.2, len(ks) - 0.6)
    ax.set_ylim(25, 70)
    ax.set_ylabel("% correct, first 200 test prompts", color=INK)
    ax.set_title("L11H23: its damage sits in the last 3 rows (query label, \"contains\", \"the\")", color=INK,
                 fontsize=10, loc="left")
    style(ax)
    ax.legend(frameon=False, fontsize=8, labelcolor=INK, loc="lower right")
    fig.tight_layout()
    fig.savefig(out / ET_EVAL / "figure_et_oracle_rows.png")


def entity_tracking(out: Path) -> None:
    """every entity tracking figure whose data is there"""
    for figure, needs in ((figure_et_roles, f"{ET_PROGRAMS}.csv"), (figure_et_standing, f"{ET_PROGRAMS}.csv"),
                          (figure_et_per_head, f"per_head_{ET_PROGRAMS}.jsonl"),
                          (figure_et_oracle_rows, f"oracle_rows_{ET_PROGRAMS}.json")):
        if (out / ET_EVAL / needs).exists():
            figure(out)
        else:
            print(f"[figures] {figure.__name__}: no {needs} yet")
