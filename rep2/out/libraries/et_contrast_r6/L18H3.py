def predict_attention_map(sentence: str, tokenizer):
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    M = np.zeros((n, n), dtype=np.float64)

    def bare(t):
        return t.lstrip("\u2581").lower()

    # Per-token coarse POS and dependency label from spaCy (first overlapping spaCy token).
    doc = spacy_parse(sentence)
    al = align_tokens_to_spacy(sentence, tokens, tokenizer)
    pos = [doc[sids[0]].pos_ if sids else "X" for sids in al]
    dep = [doc[sids[0]].dep_ if sids else "" for sids in al]

    # Baseline: strong attention-sink on BOS for ordinary tokens, small self / previous-token mass.
    SINK = 0.92
    SELF = 0.02
    PREV = 0.01
    DIFFUSE = 1.0 - SINK - SELF - PREV  # ~0.05, spread over earlier tokens
    for i in range(n):
        M[i, 0] += SINK
        M[i, i] += SELF
        if i > 0:
            M[i, i - 1] += PREV
    for i in range(n):
        if i > 1:
            M[i, 1:i] += DIFFUSE / (i - 1)
        else:
            M[i, 0] += DIFFUSE

    # (1) Induction for prepositions: an ADP that recurs attends to the token that
    # followed its earlier occurrences. Recency decay is steep enough that the
    # most recent occurrence dominates, but older occurrences keep some mass.
    TAU = 5.0
    for i in range(1, n):
        if pos[i] != "ADP":
            continue
        tgts = [j for j in range(1, i) if bare(tokens[j - 1]) == bare(tokens[i])]
        if not tgts:
            continue
        row = np.zeros(n)
        row[0] = 0.05
        row[i] += 0.03
        if i > 0:
            row[i - 1] += 0.02
        ws = np.array([np.exp(-(i - j) / TAU) for j in tgts])
        ws = ws / ws.sum() * 0.90
        for j, w in zip(tgts, ws):
            row[j] += w
        M[i] = row

    # (2) Query retrieval: find the last repeated bigram. Its earlier occurrence points
    # to the clause subject that governed that context. Tokens after the query slot
    # retrieve that entity, with weaker diffuse mass over other clause subjects.
    q = None
    earlier = []
    for cand in range(n - 1, 1, -1):
        ps = [p for p in range(2, cand)
              if bare(tokens[p]) == bare(tokens[cand])
              and bare(tokens[p - 1]) == bare(tokens[cand - 1])]
        if ps:
            q = cand
            earlier = ps
            break

    if q is not None:
        targets = []
        for p in earlier:
            for k in range(p - 2, max(-1, p - 9), -1):
                if pos[k] in ("NOUN", "PROPN") and pos[k - 1] != "ADP":
                    targets.append(k)
                    break
        targets = sorted(set(targets))

        subjects = [k for k in range(1, q) if pos[k] in ("NOUN", "PROPN") and dep[k] == "nsubj"]

        if targets:
            for i in range(q + 1, n):
                row = np.zeros(n)
                row[0] = 0.20
                row[i] += 0.03
                if i > 0:
                    row[i - 1] += 0.02
                w = 0.60 / len(targets)
                for j in targets:
                    if j < i:
                        row[j] += w
                subs = [k for k in subjects if k < i]
                if subs:
                    for k in subs:
                        row[k] += 0.12 / len(subs)
                M[i] = row

    M = apply_causal_mask(M)
    return tokens, make_row_stochastic(M)
