def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    if n == 0:
        return tokens, np.zeros((0, 0))

    # Identify tokens that belong to proper nouns (names) via spaCy alignment.
    doc = _get_nlp()(sentence)
    aligned = align_tokens_to_spacy(sentence, tokens, tokenizer)
    is_name = np.zeros(n, dtype=bool)
    for i, sids in enumerate(aligned):
        if any(doc[s].pos_ == "PROPN" for s in sids if s < len(doc)):
            is_name[i] = True

    # Dominant sink on the first token, moderate self-attention,
    # weak name-to-earlier-name attention, small baseline elsewhere.
    w = np.full((n, n), 1e-3, dtype=np.float64)
    w[:, 0] = np.exp(6.0)                       # first-token sink
    np.fill_diagonal(w, np.maximum(np.diag(w), np.exp(3.0)))  # self-attention
    for i in range(n):
        if not is_name[i]:
            continue
        for j in range(1, i):
            if is_name[j]:
                w[i, j] = max(w[i, j], np.exp(1.0))  # name -> earlier name

    w = apply_causal_mask(w)
    return tokens, make_row_stochastic(w)
