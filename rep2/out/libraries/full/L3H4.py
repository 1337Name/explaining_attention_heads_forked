def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    if n == 0:
        return tokens, np.zeros((0, 0))

    # Linguistic features: map model tokens to spaCy POS tags
    doc = spacy_parse(sentence)
    align = align_tokens_to_spacy(sentence, tokens, tokenizer)
    pos = []
    for sids in align:
        if sids:
            pos.append(doc[sids[0]].pos_)
        else:
            pos.append("X")

    is_punct = [t.strip("\u0120") in {".", ",", "!", "?"} for t in tokens]
    is_content = [p in ("NOUN", "PROPN", "VERB") for p in pos]

    M = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        # Attention-sink behavior: strong bias toward the first token
        M[i, 0] += 0.30
        # Self-attention
        M[i, i] += 0.15
        # Previous-token bias
        if i > 0:
            M[i, i - 1] += 0.05
        # Diffuse baseline over the causal context
        M[i, : i + 1] += 0.10 / (i + 1)

        for j in range(i + 1):
            # Punctuation attends to earlier sentence boundaries
            if is_punct[i] and is_punct[j] and j != i:
                M[i, j] += 0.03
            # Content words (nouns/verbs) draw attention from later tokens
            if is_content[j] and j != i:
                M[i, j] += 0.02
            # Lexically/semantically related tokens
            if j != i and i > 0:
                sim = embedding_similarity(tokens, i, j, tokenizer)
                if sim > 0.5:
                    M[i, j] += 0.04 * sim

        # Special case: sink-dominated rows. For ordinary (non-punctuation)
        # tokens the real head sends most of its mass to the first token and
        # gives almost no mass to the token itself. Fires only for these rows.
        if i > 0 and not is_punct[i]:
            M[i, 0] += 0.90
            M[i, i] = max(M[i, i] - 0.10, 0.0)

    M = apply_causal_mask(M)
    M = make_row_stochastic(M)
    return tokens, M
