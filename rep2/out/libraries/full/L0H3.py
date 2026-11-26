def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    if n == 0:
        return tokens, np.zeros((0, 0))

    def norm(t):
        return t.replace("\u0120", "").lstrip("#").lower()

    norms = [norm(t) for t in tokens]

    # --- Added special-case handler: detect content tokens via spaCy POS ---
    # Real head: after the opening, content tokens attend almost purely to self.
    is_content = [False] * n
    try:
        doc = spacy_parse(sentence)
        aligned = align_tokens_to_spacy(sentence, tokens, tokenizer)
        for ti in range(n):
            sids = aligned[ti] if ti < len(aligned) else []
            is_content[ti] = any(
                doc[k].pos_ not in ("PUNCT", "SPACE") for k in sids
            ) if sids else False
    except Exception:
        is_content = [False] * n

    raw = np.full((n, n), -np.inf, dtype=np.float64)

    for i in range(n):
        for j in range(i + 1):
            score = 0.0
            if j == i:
                score += 2.0                       # self-attention diagonal
                # added: strong self-attention for content tokens after the opening
                if i >= 4 and is_content[i]:
                    score += 4.0
            if j == 0:
                score += 1.5                       # first-token sink
            if j < i and norms[j] == norms[i]:
                # same word type, recency-weighted
                score += 2.5 * np.exp(-(i - j) / 40.0)
            if j == i - 1:
                score += 0.5                       # previous-token bias
            if j < i and norms[j] != norms[i]:
                # weak embedding-level relatedness
                score += 1.0 * max(0.0, embedding_similarity(tokens, i, j, tokenizer))
            raw[i, j] = score

    # softmax per row over causal positions
    weights = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        row = raw[i, : i + 1]
        row = row - row.max()
        e = np.exp(row)
        weights[i, : i + 1] = e / e.sum()

    mat = apply_causal_mask(make_row_stochastic(weights))
    mat = make_row_stochastic(mat)
    return tokens, mat
