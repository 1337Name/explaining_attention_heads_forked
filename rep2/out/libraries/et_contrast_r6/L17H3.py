def predict_attention_map(sentence: str, tokenizer):
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    M = np.zeros((n, n), dtype=np.float64)

    # Linguistic features per model token (spaCy POS / dependency of the first overlapping word)
    doc = _get_nlp()(sentence)
    align = align_tokens_to_spacy(sentence, tokens, tokenizer)
    pos, dep = [], []
    for sids in align:
        if sids:
            w = doc[sids[0]]
            pos.append(w.pos_)
            dep.append(w.dep_)
        else:
            pos.append("X")
            dep.append("")

    clean = [t.replace("\u2581", "").strip() for t in tokens]
    low = [c.lower() for c in clean]

    def is_punct(i):
        return pos[i] == "PUNCT" or not any(ch.isalnum() for ch in clean[i])

    def is_aux(i):
        return pos[i] == "AUX" or dep[i] == "cop"

    def is_nominal(i):
        return pos[i] in {"NOUN", "PROPN"}

    def is_function(i):
        return pos[i] in {"ADP", "DET", "CCONJ", "SCONJ", "PART"}

    # Final query segment = tokens after the last sentence boundary
    boundaries = [i for i in range(n) if clean[i] in {".", "!", "?"}]
    seg_start = boundaries[-1] + 1 if boundaries else None

    def recency_weights(cands, ref):
        w = np.array([1.0 / (1 + (ref - j)) for j in cands], dtype=np.float64)
        return w / w.sum()

    for i in range(n):
        if i == 0:
            M[0, 0] = 1.0
            continue

        targets = {}

        def add(j, w):
            targets[j] = targets.get(j, 0.0) + w

        # Same-part-of-speech diffuse attention and repetition (earlier identical token)
        if not is_punct(i):
            for j in range(1, i):
                if pos[j] == pos[i]:
                    add(j, 0.01)
            if clean[i]:
                for j in range(i):
                    if low[j] == low[i] and clean[j]:
                        add(j, 0.05)

        # Base sink to BOS, adjusted below if a concrete target exists
        if is_punct(i):
            sink = 0.85
        elif is_aux(i):
            sink = 0.30
        elif pos[i] == "ADP":
            sink = 0.60
        else:
            sink = 0.75

        if is_aux(i):
            # Auxiliary/copula: attend to the subject it agrees with, plus local context
            for j in range(i - 1, -1, -1):
                if is_nominal(j):
                    add(j, 0.5)
                    break
            if i - 1 >= 1:
                add(i - 1, 0.1)
            add(i, 0.15)

        elif pos[i] == "ADP":
            # Function word with an earlier identical occurrence: attend to what followed it
            # (recency-weighted). Having such a concrete target lowers the sink.
            cands = [j for j in range(i - 1) if low[j] == low[i] and j + 1 < i]
            if cands:
                sink = 0.40
                w = recency_weights(cands, i)
                for j, wj in zip(cands, w):
                    add(j + 1, 0.5 * wj)

        elif seg_start is not None and i >= seg_start and not is_punct(i):
            # Final query segment: recency-weighted attention to nominals in earlier segments
            cands = [j for j in range(seg_start) if is_nominal(j)]
            if cands:
                w = recency_weights(cands, seg_start)
                for j, wj in zip(cands, w):
                    add(j, 0.4 * wj)
            # Multi-token proper-noun continuation attends to its predecessor
            if pos[i] == "PROPN" and i - 1 >= seg_start and is_nominal(i - 1):
                add(i - 1, 0.2)

        # Self-attention for content tokens (small)
        if not is_aux(i):
            add(i, 0.03)

        M[i, 0] += sink
        for j, wj in targets.items():
            if j <= i:
                M[i, j] += wj

    M = apply_causal_mask(M)
    M = make_row_stochastic(M)
    return tokens, M
