def predict_attention_map(sentence: str, tokenizer):
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    # Case-insensitive token identity for repetition matching
    clean = [t.replace("\u2581", "").lower() for t in tokens]

    # Per-model-token spaCy POS (first overlapping spaCy token)
    fwd = align_tokens_to_spacy(sentence, tokens, tokenizer)
    doc = _get_nlp()(sentence)
    pos = [doc[sids[0]].pos_ if sids else "X" for sids in fwd]

    # A token looks name-like if spaCy says PROPN or its surface form is capitalized
    def name_like(k):
        if k <= 0 or k >= n:
            return False
        surf = tokens[k].replace("\u2581", "")
        return pos[k] == "PROPN" or (surf[:1].isupper())

    # Baseline BOS sink by part of speech (raw weight before normalization)
    SINK = {"PUNCT": 0.90, "ADP": 0.85, "AUX": 0.90, "VERB": 0.80,
            "PART": 0.85, "SCONJ": 0.85, "CCONJ": 0.85}

    M = np.zeros((n, n), dtype=np.float64)
    M[0, 0] = 1.0

    for i in range(1, n):
        row = np.zeros(n, dtype=np.float64)
        p = pos[i]
        sink = SINK.get(p, 0.88)

        # 1) Induction: an earlier identical token points at the token that
        #    followed it, when that successor is name-like. Fires more strongly
        #    for prepositions, and then takes mass away from the sink.
        cands = []
        if clean[i]:
            cands = [j for j in range(1, i)
                     if clean[j] == clean[i] and j + 1 <= i and name_like(j + 1)]
        if cands:
            w = np.array([np.exp(-(i - j) / 24.0) for j in cands])
            w = w / w.sum()
            ind = 0.6 if p == "ADP" else 0.15
            sink = sink * (1.0 - ind)
            for j, wj in zip(cands, w):
                row[j + 1] += ind * wj

        # 2) Sink on BOS
        row[0] += sink

        # 3) Diffuse residual over recent tokens (keeps some local mass,
        #    so punctuation rows don't collapse to pure sink)
        dw = np.array([np.exp(-(i - j) / 8.0) for j in range(1, i + 1)])
        dw = dw / dw.sum()
        row[1:i + 1] += 0.08 * dw

        M[i] = row

    M = apply_causal_mask(M)
    M = make_row_stochastic(M)
    return tokens, M
