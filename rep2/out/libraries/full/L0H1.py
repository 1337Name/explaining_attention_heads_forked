def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    if n == 0:
        return tokens, np.zeros((0, 0))

    # Normalize token identity so 'Ġit' and 'ĠIt' are treated as related
    def norm(t):
        return t.lstrip("\u0120").lower()

    normed = [norm(t) for t in tokens]
    logits = np.full((n, n), -1e9, dtype=np.float64)

    for i in range(n):
        # Special case: a token with no earlier occurrence of its identity
        # (and not the first token) is almost entirely self-attending in the
        # real head, and does not sink to the first token.
        is_new = i > 0 and not any(normed[k] == normed[i] for k in range(i))
        for j in range(i + 1):
            if j == i:
                s = 7.0 if is_new else 3.0      # self-attention (boosted for new tokens)
            elif normed[j] == normed[i]:
                # earlier occurrence of same token; favor recent ones
                s = 2.0 + 0.5 * (j / max(i, 1))
            elif j == 0:
                s = 0.0 if is_new else 1.0      # first-token sink (suppressed for new tokens)
            else:
                s = 0.0
                if j == i - 1:
                    s += 0.3                    # weak previous-token bias
                s += 0.5 * max(embedding_similarity(tokens, i, j, tokenizer), 0.0)
            logits[i, j] = s

    # Softmax over the causal window of each row
    weights = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        row = logits[i, : i + 1]
        row = np.exp(row - row.max())
        weights[i, : i + 1] = row / row.sum()

    matrix = apply_causal_mask(make_row_stochastic(weights))
    matrix = make_row_stochastic(matrix)
    return tokens, matrix
