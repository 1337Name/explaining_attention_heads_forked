def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    if n == 0:
        return tokens, np.zeros((0, 0))

    raw = np.full((n, n), 0.02, dtype=np.float64)  # small diffuse background

    for i in range(n):
        # Dominant attention-sink behaviour on the first token
        if i > 0:
            raw[i, 0] += 6.0
        # Self-attention
        raw[i, i] += 2.0
        # Previous-token attention
        if i > 0:
            raw[i, i - 1] += 1.0
        # Earlier repeats of the same token, and semantically related tokens
        for j in range(i):
            if j == 0:
                continue
            if tokens[j] == tokens[i]:
                raw[i, j] += 0.8
            else:
                sim = embedding_similarity(tokens, i, j, tokenizer)
                if sim > 0.3:
                    raw[i, j] += 0.4 * sim

    # Special case: attention-sink lock.
    # The head gives roughly 90%+ of each non-initial row to the first token.
    # If the first-token weight is below a 0.9 share of the row, raise it to
    # that share. All other weights are left as they are, and rows that already
    # meet the target are unchanged.
    target_sink_share = 0.9
    for i in range(1, n):
        rest = raw[i, 1:i + 1].sum()  # all non-sink mass in the causal row
        needed = target_sink_share / (1.0 - target_sink_share) * rest
        if raw[i, 0] < needed:
            raw[i, 0] = needed

    M = apply_causal_mask(raw)
    M = make_row_stochastic(M)
    return tokens, M
