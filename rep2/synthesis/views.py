"""copied from paper (program_synthesis.py)"""
import numpy as np

STRATA = [("high", 0.75, 1.0, 15), ("upper-mid", 0.50, 0.75, 10),
          ("lower-mid", 0.25, 0.50, 10), ("low", 0.0, 0.25, 10)]
MIN_WEIGHT = 0.01
MAX_BORING = 3


def _edge_lines(edges, tokens):
    return [f"  '{tokens[i]}'[{i}] -> '{tokens[j]}'[{j}] ({w:.3f})" for i, j, w in edges]


def represent_head(tokens, attention, sentence, strata=STRATA,
                   min_weight=MIN_WEIGHT, max_boring=MAX_BORING):
    """Render one head's attention on one sentence as stratified text.

    Edges are bucketed by weight QUANTILE (not raw rank), so a head whose mass
    sits on the diagonal still shows its off-diagonal structure. Self-attention
    and first-token edges are capped per stratum so they cannot crowd out the
    signal that distinguishes one head from another.
    """
    n = len(tokens)
    edges = [(i, j, float(attention[i, j]))
             for i in range(n) for j in range(i + 1)
             if attention[i, j] >= min_weight]
    if not edges:
        return f'Sentence: "{sentence}"\n  (no edges above {min_weight})'

    weights = np.array([w for _, _, w in edges])
    out = [f'Sentence: "{sentence}"']
    for label, lo_q, hi_q, cap in strata:
        lo, hi = np.quantile(weights, lo_q), np.quantile(weights, hi_q)
        band = [e for e in edges if (lo <= e[2] <= hi if hi_q == 1.0 else lo <= e[2] < hi)]
        if not band:
            continue
        band.sort(key=lambda e: -e[2])
        kept, n_self, n_first, dropped = [], 0, 0, 0
        for i, j, w in band:
            if i == j:
                if n_self >= max_boring: dropped += 1; continue
                n_self += 1
            elif j == 0:
                if n_first >= max_boring: dropped += 1; continue
                n_first += 1
            kept.append((i, j, w))
            if len(kept) >= cap: break
        if not kept:
            continue
        out.append(f"\n{label} attention (p{int(lo_q*100)}-p{int(hi_q*100)}, {lo:.3f}-{hi:.3f}):")
        out.extend(_edge_lines(kept, tokens))
        if dropped:
            out.append(f"  (+ {dropped} more self-attention / first-token edges)")
    return "\n".join(out)


def represent_comparison(tokens, real, pred, sentence,
                         min_weight=MIN_WEIGHT, max_per_section=15):
    """Render real-vs-predicted disagreement, split by direction.

    under-predicted = real > pred  (structure the program MISSES)
    over-predicted  = pred > real  (structure the program HALLUCINATES)
    Agreeing self-attention is suppressed so the diff stays readable.
    """
    n = len(tokens)
    under, over = [], []
    for i in range(n):
        for j in range(i + 1):
            r, p = float(real[i, j]), float(pred[i, j])
            if r < min_weight and p < min_weight:
                continue
            d = r - p
            if abs(d) < 0.05 and i == j:
                continue
            (under if d > 0 else over).append((i, j, r, p, abs(d)))
    under.sort(key=lambda x: -x[4]); over.sort(key=lambda x: -x[4])

    def fmt(edges):
        lines = [f"  '{tokens[i]}'[{i}] -> '{tokens[j]}'[{j}] (real: {r:.3f}, pred: {p:.3f})"
                 for i, j, r, p, _ in edges[:max_per_section]]
        if len(edges) > max_per_section:
            lines.append(f"  (+ {len(edges) - max_per_section} more)")
        return lines

    out = [f'Sentence: "{sentence}"']
    if under:
        out.append(f"under-predicted (real > pred, {len(under)} edges):"); out += fmt(under)
    if over:
        out.append(f"over-predicted (pred > real, {len(over)} edges):"); out += fmt(over)
    if not under and not over:
        out.append("  (no disagreement above threshold)")
    return "\n".join(out)


def format_head_examples(head_data, layer, head, num_examples=5, seed=42):
    """Sample sentences for one head and render each. Deterministic per head."""
    import random
    rng = random.Random(seed + layer * 1000 + head)
    sel = rng.sample(head_data, num_examples) if len(head_data) > num_examples else list(head_data)
    return "\n\n".join(
        f"Example {k + 1}:\n{represent_head(d['tokens'], d['attention'][layer, head], d['sentence'])}"
        for k, d in enumerate(sel))



""" END copied from paper """