def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    if n == 0:
        return tokens, np.zeros((0, 0))

    raw = [t.lstrip("\u2581") for t in tokens]
    clean = [r.lower() for r in raw]
    punct_set = {",", ".", ";", ":", "!", "?"}
    is_punct = [c in punct_set for c in clean]

    # Repetition: tokens that recur are frame/function words of a template.
    counts = {}
    for c in clean:
        if c and c not in punct_set:
            counts[c] = counts.get(c, 0) + 1
    repeated = {c for c, k in counts.items() if k >= 2}

    # Slot values: a non-repeated, capitalized, word-like token directly after a
    # repeated (non-punctuation) frame word. Excluding repeated tokens keeps frame
    # words such as a recurring preposition-like label from being treated as values.
    is_value = [
        (j >= 2 and clean[j - 1] in repeated and not is_punct[j - 1]
         and len(raw[j]) > 0 and raw[j][0].isupper() and raw[j].isalnum()
         and clean[j] not in repeated)
        for j in range(n)
    ]

    m = np.zeros((n, n), dtype=np.float64)

    # 1) Attention sink on the first token, with weak self / previous-token components.
    for i in range(n):
        m[i, 0] += 0.68
        m[i, i] += 0.02
        if i >= 1:
            m[i, i - 1] += 0.03

    # 2) Repetition: attend to earlier occurrences of the same token identity.
    for i in range(1, n):
        if not clean[i]:
            continue
        prev_same = [j for j in range(1, i) if clean[j] == clean[i]]
        for j in prev_same:
            m[i, j] += 0.04 / len(prev_same)

    # 3) Clause boundary: attend to the most recent earlier punctuation mark (weaker).
    for i in range(n):
        last_punct = None
        for j in range(i - 1, 0, -1):
            if is_punct[j]:
                last_punct = j
                break
        if last_punct is not None:
            m[i, last_punct] += 0.02

    # 4) Induction: only for non-punctuation queries, weaker than before.
    for i in range(1, n):
        if not clean[i] or is_punct[i]:
            continue
        matches = [j for j in range(1, i) if clean[j - 1] == clean[i] and not is_punct[j - 1]]
        for j in matches:
            m[i, j] += 0.06 / len(matches)

    # 5) Slot-value lookup. Values whose preceding frame word matches the query get
    #    the larger share, weighted toward recent occurrences; all earlier values
    #    share a small diffuse component.
    for i in range(2, n):
        if is_punct[i]:
            continue
        vals = [j for j in range(2, i) if is_value[j]]
        if not vals:
            continue
        same = [j for j in vals if clean[j - 1] == clean[i]]
        if same:
            w = np.array([j / i for j in same], dtype=np.float64)
            w = w / w.sum()
            for j, wj in zip(same, w):
                m[i, j] += 0.12 * wj
        for j in vals:
            m[i, j] += 0.03 / len(vals)

    m = apply_causal_mask(m)
    m = make_row_stochastic(m)
    return tokens, m
