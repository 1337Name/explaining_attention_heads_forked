def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    if n == 0:
        return tokens, np.zeros((0, 0))

    # Linguistic features: coarse POS per model token via spaCy alignment
    doc = spacy_parse(sentence)
    fwd = align_tokens_to_spacy(sentence, tokens, tokenizer)
    pos = []
    for sids in fwd:
        if sids:
            pos.append(doc[sids[0]].pos_)
        else:
            pos.append("X")

    content_pos = {"NOUN", "PROPN", "VERB"}
    is_content = [p in content_pos for p in pos]
    norm = [t.lstrip("\u0120").lower() for t in tokens]

    M = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        scores = np.zeros(i + 1, dtype=np.float64)

        # Positional components: first-token sink, self, previous token
        scores[0] += 2.5
        scores[i] += 1.0
        if i > 0:
            scores[i - 1] += 0.5

        for j in range(i + 1):
            if j == 0 or j == i:
                continue
            # Repeated word / same lemma-like form
            if norm[j] == norm[i] and norm[i] != "":
                scores[j] += 1.0
            # Embedding-space relatedness
            sim = embedding_similarity(tokens, i, j, tokenizer)
            if sim > 0:
                scores[j] += 0.5 * sim
            # Content-word attraction (heads of phrases, salient nouns/verbs)
            if is_content[j]:
                scores[j] += 0.4
            # Mild recency preference
            scores[j] += 0.1 * (j / max(i, 1))

        M[i, : i + 1] = scores

    M = apply_causal_mask(M)
    M = make_row_stochastic(M)

    # Special case: first-token sink regime. In the observed head, nearly every
    # non-initial query puts most of its mass on the first token and very little
    # on self/repeated tokens. Blend the normalized row toward the sink; row 0
    # is untouched (it can only attend to itself).
    SINK_BETA = 0.75
    for i in range(1, n):
        sink = np.zeros(n, dtype=np.float64)
        sink[0] = 1.0
        M[i] = (1.0 - SINK_BETA) * M[i] + SINK_BETA * sink

    M = apply_causal_mask(M)
    M = make_row_stochastic(M)
    return tokens, M
