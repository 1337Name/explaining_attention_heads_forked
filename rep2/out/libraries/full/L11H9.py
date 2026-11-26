def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    if n == 0:
        return tokens, np.zeros((0, 0))

    # Linguistic features: content nouns (NOUN/PROPN) per model token
    doc = spacy_parse(sentence)
    aligned = align_tokens_to_spacy(sentence, tokens, tokenizer)
    is_noun = np.zeros(n, dtype=bool)
    for ti, sids in enumerate(aligned):
        for k in sids:
            if k < len(doc) and doc[k].pos_ in ("NOUN", "PROPN"):
                is_noun[ti] = True

    norm = [t.lstrip("\u0120").lower() for t in tokens]

    M = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(i + 1):
            w = 0.05                      # small uniform background
            if j == 0:
                w += 2.0                  # attention sink on first token
            if j == i:
                w += 1.0                  # self-attention
            elif j == i - 1:
                w += 0.3                  # previous-token bias
            if j < i and norm[i] and norm[j] == norm[i]:
                w += 1.0                  # repeated word / same lemma
            if j < i and is_noun[j]:
                w += 0.4                  # content-noun attraction
            M[i, j] = w

    # Special case: the head is a near-global sink on the first token.
    # For every non-initial query, route ~90% of the row to token 0 and
    # keep the original relative weights for all other visible tokens.
    SINK_FRAC = 0.9
    for i in range(1, n):
        others = M[i, 1:i + 1].sum()
        M[i, 0] = others * SINK_FRAC / (1.0 - SINK_FRAC)

    M = apply_causal_mask(M)
    return tokens, make_row_stochastic(M)
