def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    if n == 0:
        return tokens, np.zeros((0, 0))

    M = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        # Diffuse small baseline over all causal positions
        row = np.full(i + 1, 0.02)
        # Strong attention sink on the first token
        row[0] += 0.5
        # Self-attention
        row[i] += 0.15
        # Previous-token attention
        if i >= 1:
            row[i - 1] += 0.10
        # Repeated-token / lexical-relative attention
        for j in range(i):
            if tokens[j] == tokens[i]:
                row[j] += 0.10
            else:
                sim = embedding_similarity(tokens, i, j, tokenizer)
                if sim > 0.5:
                    row[j] += 0.05 * sim

        # Special case: the head is a dominant attention sink. From position 2
        # onward, the first token takes ~60% of the row, so the remaining
        # (self / previous / lexical) weights are pushed down accordingly.
        if i >= 2:
            target_sink = 0.6
            rest = row[1:].sum()
            row[0] = max(row[0], target_sink / (1.0 - target_sink) * rest)

        M[i, : i + 1] = row

    M = apply_causal_mask(M)
    M = make_row_stochastic(M)
    return tokens, M
