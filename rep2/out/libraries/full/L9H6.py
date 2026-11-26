def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    if n == 0:
        return tokens, np.zeros((0, 0))

    # Linguistic features per model token (via spaCy alignment)
    doc = _get_nlp()(sentence)
    align = align_tokens_to_spacy(sentence, tokens, tokenizer)
    pos = [doc[sids[0]].pos_ if sids else "X" for sids in align]

    clean = [t.lstrip("\u0120").lower() for t in tokens]
    is_punct = [(c == "" or all(not ch.isalnum() for ch in c)) for c in clean]
    is_noun = [p in ("NOUN", "PROPN") for p in pos]
    is_ref = [
        (p in ("DET", "PRON", "ADJ")) or c in ("her", "his", "their", "its", "it", "they", "them")
        for p, c in zip(pos, clean)
    ]

    M = np.zeros((n, n), dtype=np.float64)
    last_noun = None
    for i in range(n):
        row = M[i]
        # Sink on first token: strong from punctuation / sentence boundaries
        row[0] += 1.5 if (is_punct[i] or i == 0) else 0.4
        # Self and previous-token components
        row[i] += 0.6
        if i > 0:
            row[i - 1] += 0.2
        # Attention to earlier nouns (entities / salient objects), recency-weighted
        for j in range(i):
            if is_noun[j]:
                row[j] += 0.25 * (0.97 ** (i - j))
                if clean[j] == clean[i] and clean[i] != "":
                    row[j] += 0.8  # repeated entity
        # Referring words attend to most recent noun
        if is_ref[i] and last_noun is not None:
            row[last_noun] += 0.5
        if is_noun[i]:
            last_noun = i

        # Special case: content tokens route most attention to the first token
        # (the real head is a near-sink for content words; self/previous-token
        # and noun components are kept only as a small residual).
        if i > 0 and not is_punct[i]:
            residual = row.copy()
            residual[0] = 0.0
            s = residual.sum()
            if s > 0:
                residual = residual / s * 0.10
            row[:] = residual
            row[0] = 0.90

    M = apply_causal_mask(M)
    return tokens, make_row_stochastic(M)
