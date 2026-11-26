def predict_attention_map(sentence: str, tokenizer):
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    doc = spacy_parse(sentence)
    al = align_tokens_to_spacy(sentence, tokens, tokenizer)

    clean = [t.lstrip("\u2581") for t in tokens]

    # Content-noun flag per model token (from spaCy POS)
    content = np.zeros(n, dtype=bool)
    for ti, sids in enumerate(al):
        for si in sids:
            if si < len(doc) and doc[si].pos_ in ("NOUN", "PROPN"):
                content[ti] = True

    # Query: most recent "<X> <label>" pattern where X is the repeated marker
    # that precedes a label; we find the last occurrence of a token that is
    # followed by a label already seen earlier in the text.
    qpos = None
    for k in range(n - 2, -1, -1):
        if clean[k] == "Box":
            qpos = k
            break

    # Targets: content nouns that introduced an earlier occurrence of the
    # same (marker, label) pair as the query.
    targets = np.zeros(n, dtype=bool)
    if qpos is not None and qpos + 1 < n:
        label = clean[qpos + 1]
        for p in range(qpos):
            if clean[p] == "Box" and p + 1 < n and clean[p + 1] == label:
                for q in range(p - 1, max(-1, p - 9), -1):
                    if content[q]:
                        targets[q] = True
                        break

    has_targets = targets.any()

    M = np.zeros((n, n), dtype=np.float64)
    M[0, 0] = 1.0
    for i in range(1, n):
        # Query-region rows (after the final marker) divert some mass from the
        # sink to the object linked to the queried label.
        in_query = has_targets and qpos is not None and i > qpos

        sink = 0.6 if in_query else 0.9
        rest = 1.0 - sink

        w = np.zeros(i + 1)
        w[0] = sink

        # Generic, low-weight attention: content nouns, previous token,
        # and earlier repeats of the current token.
        scores = np.zeros(i + 1)
        for j in range(1, i + 1):
            s = 0.0
            if content[j]:
                s += 1.0
            if j == i - 1:
                s += 0.5
            if j < i and clean[j] == clean[i]:
                s += 0.5
            scores[j] = s

        tmass = 0.0
        if in_query:
            tgt_idx = [j for j in range(1, i + 1) if targets[j]]
            if tgt_idx:
                tmass = 0.25
                for j in tgt_idx:
                    w[j] += tmass / len(tgt_idx)

        gmass = rest - tmass
        tot = scores[1:].sum()
        if tot > 0 and gmass > 0:
            w[1:] += gmass * scores[1:] / tot
        else:
            w[0] += gmass

        M[i, : i + 1] = w

    M = apply_causal_mask(M)
    M = make_row_stochastic(M)
    return tokens, M
