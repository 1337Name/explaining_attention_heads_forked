def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    if n == 0:
        return tokens, np.zeros((0, 0))

    M = np.zeros((n, n), dtype=np.float64)

    # 1. Attention-sink behaviour: strong weight on the first token,
    #    stronger for early positions (as in the examples).
    for i in range(n):
        M[i, 0] += 0.6 if i <= 4 else 0.35

    # 2. Self-attention and a weak previous-token bias.
    for i in range(n):
        M[i, i] += 0.25
        if i > 0:
            M[i, i - 1] += 0.08

    # 3. Attention to earlier occurrences of the same (or very similar) token.
    clean = [t.lstrip("\u0120") for t in tokens]
    for i in range(n):
        for j in range(i):
            if clean[i] and clean[i].lower() == clean[j].lower():
                M[i, j] += 0.4
            elif i != j and clean[i] and clean[j] and len(clean[i]) > 2:
                sim = embedding_similarity(tokens, i, j, tokenizer)
                if sim > 0.5:
                    M[i, j] += 0.15 * sim

    # 4. Syntactic component: attend to the spaCy head of the current word
    #    (mapped back to the latest model token covering that head before i).
    try:
        doc = _get_nlp()(sentence)
        fwd = align_tokens_to_spacy(sentence, tokens, tokenizer)
        back = align_spacy_to_tokens(sentence, tokens, tokenizer)
        for i in range(n):
            if not fwd[i]:
                continue
            w = doc[fwd[i][0]]
            h = w.head.i
            if h == w.i or h >= len(back):
                continue
            cands = [j for j in back[h] if j < i]
            if cands:
                M[i, max(cands)] += 0.35
    except Exception:
        pass

    # 5. Mild local-window bias for content tokens near the query.
    for i in range(n):
        for j in range(max(0, i - 3), i):
            M[i, j] += 0.03

    # 6. Special-case handler (sink-dominant regime).
    #    Real heads of this type send most mass to the first token and
    #    almost none to repeats of earlier non-initial tokens.
    if n >= 8:
        for i in range(1, n):
            M[i, 0] += 0.5
        for i in range(n):
            for j in range(1, i):
                if clean[i] and clean[i].lower() == clean[j].lower():
                    # cancel most of the step-3 repeat bonus
                    M[i, j] = max(0.0, M[i, j] - 0.38)

    M = apply_causal_mask(M)
    M = make_row_stochastic(M)
    return tokens, M
