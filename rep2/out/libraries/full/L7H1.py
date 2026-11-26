def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    if n == 0:
        return tokens, np.zeros((0, 0))

    M = np.zeros((n, n), dtype=np.float64)
    boundary = {".", ",", "!", "?", '!"', '."', ',"', "?\""}

    last_boundary = None
    for i in range(n):
        # Attention sink on the first token (dominant in the examples)
        M[i, 0] += 1.0

        # Self-attention
        M[i, i] += 0.8

        # Mild previous-token bias
        if i - 1 >= 0:
            M[i, i - 1] += 0.3

        # Attend to the most recent sentence/clause boundary punctuation
        if last_boundary is not None and last_boundary < i:
            M[i, last_boundary] += 0.6

        # Copy / morphological-relative attention to earlier tokens
        for j in range(i):
            if tokens[j] == tokens[i] and j != i:
                M[i, j] += 0.4
            else:
                sim = embedding_similarity(tokens, i, j, tokenizer)
                if sim > 0.3:
                    M[i, j] += 0.2 * sim

        if tokens[i] in boundary:
            last_boundary = i

    # Token-specific boosts: boundary tokens look to the previous boundary
    prev_b = None
    for i in range(n):
        if tokens[i] in boundary:
            if prev_b is not None:
                M[i, prev_b] += 0.5
            prev_b = i

    M = apply_causal_mask(M)
    M = make_row_stochastic(M)

    # Special case: first-token sink regime. When the sequence opens with a
    # word token and is long enough for the sink to dominate, most heads'
    # mass goes to token 0 and the local/copy edges are near zero in the real
    # attention. Blend each non-initial row toward the sink. Both the sink
    # one-hot and the original row are causal and row-stochastic, so the
    # blend stays valid.
    if n >= 2 and tokens[0] not in boundary:
        SINK_WEIGHT = 0.88
        for i in range(1, n):
            sink_row = np.zeros(n, dtype=np.float64)
            sink_row[0] = 1.0
            M[i] = SINK_WEIGHT * sink_row + (1.0 - SINK_WEIGHT) * M[i]
        M = apply_causal_mask(M)
        M = make_row_stochastic(M)

    return tokens, M
