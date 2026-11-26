def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    M = np.zeros((n, n), dtype=np.float64)

    boundary_marks = {".", "!", "?", "\u010a", "\u010a\u010a", "!\u010a"}
    last_boundary = None

    for i in range(n):
        # Original defaults
        sink = 2.0 if i < 10 else 0.6
        self_w = 0.8
        prev_w = 0.5 if i > 0 else 0.0
        boundary_w = 0.6

        # Special case: late positions in the sink-dominated regime.
        # Real attention concentrates on token 0 here, and the boundary /
        # self / previous-token-after-boundary edges are near zero.
        if i >= 10:
            sink = 8.0
            self_w = 0.1
            if i > 0 and tokens[i - 1] in boundary_marks:
                prev_w = 0.0
            boundary_w = 0.2

        # Attention sink on the first token
        M[i, 0] += sink

        # Self-attention
        M[i, i] += self_w

        # Previous-token attention
        if i > 0:
            M[i, i - 1] += prev_w

        # Attend to the most recent sentence boundary (period / newline)
        if last_boundary is not None and last_boundary < i:
            M[i, last_boundary] += boundary_w

        # Weak recency-decaying background over the prefix (unchanged)
        for j in range(i + 1):
            M[i, j] += 0.02 * np.exp(-(i - j) / 8.0)

        if tokens[i] in boundary_marks:
            last_boundary = i

    M = apply_causal_mask(M)
    M = make_row_stochastic(M)
    return tokens, M
