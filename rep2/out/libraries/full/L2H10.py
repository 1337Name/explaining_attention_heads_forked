def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    if n == 0:
        return tokens, np.zeros((0, 0))

    M = np.zeros((n, n), dtype=np.float64)

    # Syntactic alignment: model tokens -> spaCy tokens and their heads
    doc = _get_nlp()(sentence)
    fwd = align_tokens_to_spacy(sentence, tokens, tokenizer)

    # Map each spaCy token to the model-token indices covering it
    spacy_to_model = [[] for _ in doc]
    for ti, sids in enumerate(fwd):
        for si in sids:
            if si < len(spacy_to_model):
                spacy_to_model[si].append(ti)

    clean = [t.lstrip("\u0120").lower() for t in tokens]

    for i in range(n):
        # Self-attention (strongest component)
        M[i, i] += 1.0
        # Attention sink on the first token
        M[i, 0] += 0.4
        # Previous-token attention
        if i > 0:
            M[i, i - 1] += 0.5

        # Early-position sink: tokens near the start of the text attend
        # strongly to the first token, with the effect decaying by position,
        # and attend less to themselves.
        if 1 <= i < 12:
            M[i, 0] += max(0.0, 0.9 - 0.08 * i)
            M[i, i] = max(0.0, M[i, i] - 0.5)

        for j in range(i):
            # Repeated surface form
            if clean[i] and clean[i] == clean[j]:
                M[i, j] += 0.8
            else:
                # Embedding-similar earlier tokens
                sim = embedding_similarity(tokens, i, j, tokenizer)
                if sim > 0.5:
                    M[i, j] += 0.3 * sim

        # Syntactic head attention: attend to earlier tokens covering the head
        for si in fwd[i]:
            if si >= len(doc):
                continue
            h = doc[si].head.i
            if h == si:
                continue
            for j in spacy_to_model[h]:
                if j <= i and j != i:
                    M[i, j] += 0.4

    M = apply_causal_mask(M)
    M = make_row_stochastic(M)
    return tokens, M
