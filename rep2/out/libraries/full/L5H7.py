def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    if n == 0:
        return tokens, np.zeros((0, 0))

    # Syntactic head mapping via spaCy alignment
    try:
        doc = _get_nlp()(sentence)
        fwd = align_tokens_to_spacy(sentence, tokens, tokenizer)
        # model-token indices covering each spaCy token
        inv = [[] for _ in doc]
        for ti, sids in enumerate(fwd):
            for si in sids:
                if si < len(inv):
                    inv[si].append(ti)
        head_of = [None] * n
        for ti, sids in enumerate(fwd):
            if not sids:
                continue
            w = doc[sids[0]]
            h = w.head.i
            if h == w.i or not inv[h]:
                continue
            cands = [c for c in inv[h] if c < ti]
            if cands:
                head_of[ti] = cands[-1]
    except Exception:
        head_of = [None] * n

    M = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        # Sink on first token (strongest, esp. for content/function words)
        M[i, 0] += 0.30
        # Self attention
        M[i, i] += 0.10
        # Previous token (local positional pattern)
        if i - 1 >= 0:
            M[i, i - 1] += 0.12
        # Repeated tokens: attend to earlier occurrences of same word
        prev_same = [j for j in range(i) if tokens[j].lstrip("\u0120").lower()
                     == tokens[i].lstrip("\u0120").lower() and j != 0]
        if prev_same:
            for j in prev_same[-2:]:
                M[i, j] += 0.12
        # Syntactic head attention
        if head_of[i] is not None:
            M[i, head_of[i]] += 0.15
        # Semantic/embedding-similar earlier tokens (weak)
        if i > 1:
            sims = np.array([embedding_similarity(tokens, i, j, tokenizer)
                             for j in range(1, i)])
            if sims.size:
                top = np.argsort(sims)[-2:]
                for t in top:
                    if sims[t] > 0.2:
                        M[i, t + 1] += 0.05 * sims[t]
        # Uniform causal background
        M[i, : i + 1] += 0.03

    # Late-position first-token sink: past the opening tokens, this head
    # routes the bulk of its mass to the first token, with the remaining
    # structure kept at its original relative weights.
    SINK_START = 8
    SINK_FRAC = 0.85
    for i in range(SINK_START, n):
        rest = M[i, 1:i + 1].sum()
        if rest > 0:
            M[i, 0] = (SINK_FRAC / (1.0 - SINK_FRAC)) * rest

    M = apply_causal_mask(M)
    M = make_row_stochastic(M)
    return tokens, M
