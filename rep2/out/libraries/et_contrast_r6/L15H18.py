def predict_attention_map(sentence: str, tokenizer):
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    M = np.zeros((n, n), dtype=np.float64)
    if n == 0:
        return tokens, M
    M[0, 0] = 1.0

    for i in range(1, n):
        # Induction-style lookup: earlier occurrences j of the current token;
        # the head attends to the token that followed each occurrence (j + 1).
        matches = [j + 1 for j in range(1, i) if tokens[j] == tokens[i]]

        if matches:
            # Recency-weighted: nearer earlier copies get more mass.
            w = np.array([1.0 / (i - k + 1) for k in matches], dtype=np.float64)
            w /= w.sum()
            # Strong BOS sink, reduced when a retrieval target exists.
            M[i, 0] += 0.65
            M[i, i - 1] += 0.05
            for k, wk in zip(matches, w):
                M[i, k] += 0.30 * wk
        else:
            # No retrieval target: mostly attention sink on BOS.
            M[i, 0] += 0.88
            M[i, i - 1] += 0.05
            # Small diffuse remainder over earlier content tokens.
            if i > 1:
                M[i, 1:i] += 0.07 / (i - 1)
            else:
                M[i, 0] += 0.07

    M = apply_causal_mask(M)
    return tokens, make_row_stochastic(M)
