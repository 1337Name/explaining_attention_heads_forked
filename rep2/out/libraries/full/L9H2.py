def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    if n == 0:
        return tokens, np.zeros((0, 0))

    # Linguistic features via spaCy alignment (nouns / proper nouns / punctuation)
    try:
        fwd = align_tokens_to_spacy(sentence, tokens, tokenizer)
        doc = _get_nlp()(sentence)
        is_noun = np.zeros(n)
        is_punct = np.zeros(n)
        for ti, sids in enumerate(fwd):
            for si in sids:
                if si < len(doc):
                    if doc[si].pos_ in ("NOUN", "PROPN"):
                        is_noun[ti] = 1.0
                    if doc[si].pos_ == "PUNCT":
                        is_punct[ti] = 1.0
    except Exception:
        is_noun = np.zeros(n)
        is_punct = np.zeros(n)

    clean = [t.lstrip("\u0120").lower() for t in tokens]

    M = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        # Attention sink on first token
        M[i, 0] += 1.0
        # Self and previous-token attention
        M[i, i] += 0.5
        if i > 0:
            M[i, i - 1] += 0.3
        for j in range(i + 1):
            if j < i:
                # Repetition of the same word
                if clean[j] == clean[i] and clean[i] != "":
                    M[i, j] += 0.8
                else:
                    sim = embedding_similarity(tokens, i, j, tokenizer)
                    if sim > 0.5:
                        M[i, j] += 0.3 * sim
            # Content-word and sentence-boundary bias
            M[i, j] += 0.15 * is_noun[j] + 0.1 * is_punct[j]
            # Recency decay
            M[i, j] += 0.05 * np.exp(-(i - j) / 10.0)

    # Special case: in longer sequences the head is dominated by the
    # first-token sink. Real attention mass concentrates on token 0 and
    # self/repeat/recency edges are weak, so shift most off-sink mass onto
    # token 0 and damp the remaining edges. Other rows/sentences are untouched.
    if n > 8:
        for i in range(1, n):
            off = M[i, 1:i + 1].sum()
            if off > 0:
                M[i, 1:i + 1] *= 0.1
                M[i, 0] += 0.9 * off

    return tokens, make_row_stochastic(apply_causal_mask(M))
