def predict_attention_map(sentence: str, tokenizer):
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    M = np.zeros((n, n), dtype=np.float64)
    if n == 0:
        return tokens, M

    # Part-of-speech per model token (from the first overlapping spaCy token)
    doc = spacy_parse(sentence)
    align = align_tokens_to_spacy(sentence, tokens, tokenizer)
    pos = []
    for sids in align:
        pos.append(doc[sids[0]].pos_ if sids else "")
    is_noun = [p in ("NOUN", "PROPN") for p in pos]
    noun_idx = [j for j in range(n) if is_noun[j]]

    # Attention-sink baseline: every query mostly attends to the first token
    M[0, 0] = 1.0
    for i in range(1, n):
        M[i, 0] = 0.85
        M[i, i] += 0.02  # small self component
        M[i, i - 1] += 0.02  # small previous-token component

        # Content-noun retrieval: the final query (and tokens right after it in
        # a "X contains the" pattern) pull mass toward earlier nouns, weighted by
        # embedding similarity and a bias toward earlier (sentence-initial) nouns.
        candidates = [j for j in noun_idx if j < i]
        if not candidates:
            continue

        if i == n - 1:
            alpha = 0.55
        elif i == n - 2:
            alpha = 0.15
        else:
            alpha = 0.0
        if alpha == 0.0:
            continue

        scores = []
        for rank, j in enumerate(candidates):
            sim = embedding_similarity(tokens, i, j, tokenizer)
            bonus = 0.5 / (1.0 + rank)  # earlier nouns slightly favoured
            scores.append(2.0 * sim + bonus)
        scores = np.array(scores)
        scores = np.exp(scores - scores.max())
        scores /= scores.sum()

        for j, w in zip(candidates, scores):
            M[i, j] += alpha * w
        # Remove mass from the sink to keep the total balanced
        M[i, 0] *= (1.0 - alpha * 0.5)

    M = apply_causal_mask(M)
    M = make_row_stochastic(M)
    return tokens, M
