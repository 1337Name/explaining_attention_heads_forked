def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    if n == 0:
        return tokens, np.zeros((0, 0))

    # Clean token strings for comparison (strip GPT-2 space marker)
    clean = [t.lstrip("\u0120").lstrip().lower() for t in tokens]
    boundary = {".", "!", "?"}
    is_boundary = [t in boundary for t in clean]

    S = np.zeros((n, n), dtype=np.float64)

    # Uniform causal background
    for i in range(n):
        S[i, : i + 1] += 0.02

    for i in range(n):
        # Strong attention sink to the first token, especially early in text
        S[i, 0] += 1.2 if i < 5 else 0.35

        # Self and previous-token attention
        S[i, i] += 0.4
        if i >= 1:
            S[i, i - 1] += 0.15

        # Attend to the most recent sentence boundary (period) before i
        last_boundary = None
        for j in range(i - 1, -1, -1):
            if is_boundary[j]:
                last_boundary = j
                break
        if last_boundary is not None and not is_boundary[i]:
            S[i, last_boundary] += 0.35

        # Sentence-initial words get attention from the most recent sentence start
        last_start = None
        for j in range(i - 1, -1, -1):
            if j >= 1 and is_boundary[j - 1]:
                last_start = j
                break
        if last_start is not None:
            S[i, last_start] += 0.3

        # Repetition: attend to earlier occurrences of the same word
        for j in range(i):
            if clean[j] == clean[i] and clean[i] != "":
                S[i, j] += 0.4

        # Boundary tokens attend back to the start of their sentence
        if is_boundary[i]:
            S[i, 0] += 0.1

    S = apply_causal_mask(S)

    # Special case: sink-dominated head. Real attention from nearly every
    # token (except the first) puts ~0.9 mass on token 0. Route that mass
    # to the first token and distribute the remaining ~0.1 over the other
    # causal positions using the original scores' relative weights. This
    # suppresses the over-predicted self/repetition/boundary edges.
    if n >= 3:
        SINK_MASS = 0.9
        for i in range(1, n):
            residual = S[i, 1 : i + 1].copy()
            total = residual.sum()
            new_row = np.zeros(n, dtype=np.float64)
            new_row[0] = SINK_MASS
            if total > 0:
                new_row[1 : i + 1] = (1.0 - SINK_MASS) * residual / total
            else:
                new_row[0] = 1.0
            S[i, :] = new_row

    attn = make_row_stochastic(S)
    return tokens, attn
