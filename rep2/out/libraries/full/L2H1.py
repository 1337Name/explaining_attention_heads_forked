def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)

    def is_punct(t):
        clean = t.replace("\u0120", "").replace("\u010a", "").strip()
        return len(clean) > 0 and all(c in '.,!?"' for c in clean)

    punct = [is_punct(t) for t in tokens]
    M = np.full((n, n), 0.02, dtype=np.float64)  # weak uniform causal baseline

    for i in range(n):
        # Attention sink on the first token
        M[i, 0] += 1.0

        # Most recent sentence/clause boundary at or before i (for self-attention on boundaries)
        last_p = None
        for j in range(i + 1):
            if punct[j]:
                last_p = j

        # Attend to punctuation tokens across the prefix
        for j in range(i + 1):
            if punct[j]:
                M[i, j] += 0.5

        # Strong focus on the most recent boundary
        if last_p is not None:
            M[i, last_p] += 0.7

        # Self-attention boost on punctuation
        if punct[i]:
            M[i, i] += 1.0

        # Mild previous-token recency
        if i > 0:
            M[i, i - 1] += 0.2

        # --- Special-case handler (added) ---
        # Content tokens put substantially more mass on the first-token sink
        # than the default rule predicts.
        if not punct[i] and i > 0:
            M[i, 0] += 0.6

        # Punctuation tokens rarely attend to themselves as strongly as the
        # default boost implies; damp the self-weight.
        if punct[i]:
            M[i, i] -= 0.6

    return tokens, make_row_stochastic(apply_causal_mask(M))
