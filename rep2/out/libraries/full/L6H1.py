def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    M = np.zeros((n, n), dtype=np.float64)

    for i in range(n):
        # Attention-sink bias toward the first token
        M[i, 0] += 0.4
        # Self and previous-token attention
        M[i, i] += 0.2
        if i > 0:
            M[i, i - 1] += 0.2

        # Coordinating conjunctions attend to the preceding word
        word = tokens[i].lstrip("\u0120").lower()
        if word in ("and", "or", "but") and i > 0:
            M[i, i - 1] += 0.8

        # Small bonus for earlier occurrences of the same token
        for j in range(i):
            if tokens[j] == tokens[i]:
                M[i, j] += 0.2

    # Added special case: the head is dominated by the first-token sink on
    # ordinary (non-conjunction) rows, where real attention is ~0.8-0.95 on
    # token 0. Only rows that are not conjunctions are affected.
    SINK_BOOST = 3.0
    for i in range(1, n):
        word = tokens[i].lstrip("\u0120").lower()
        if word in ("and", "or", "but"):
            continue
        M[i, 0] += SINK_BOOST

    M = apply_causal_mask(M)
    M = make_row_stochastic(M)
    return tokens, M
