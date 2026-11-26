def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    if n == 0:
        return tokens, np.zeros((0, 0))

    # Normalize token strings for repeat detection (strip GPT2 space marker)
    norm = [t.replace("\u0120", "").lower() for t in tokens]

    raw = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        # Attention sink on the first token, strongest for early positions
        sink = 4.0 * np.exp(-i / 8.0) + 0.3
        raw[i, 0] += sink

        # Self-attention on the diagonal
        raw[i, i] += 1.0

        # Previous-token attention
        if i - 1 >= 0:
            raw[i, i - 1] += 0.6

        # Repeats of the same word earlier in the sentence (recency-weighted)
        for j in range(i):
            if norm[j] == norm[i] and norm[i] != "":
                raw[i, j] += 1.2 * (0.9 ** (i - j - 1)) + 0.3

        # Weak semantic/morphological similarity via input embeddings
        for j in range(i):
            if j == 0 or j == i - 1 or j == i or norm[j] == norm[i]:
                continue
            sim = embedding_similarity(tokens, i, j, tokenizer)
            if sim > 0.3:
                raw[i, j] += 0.5 * (sim - 0.3)

        # Diffuse baseline over the causal prefix
        raw[i, : i + 1] += 0.03

    # Special case: in longer prefixes the head routes most of its mass to the
    # first token ("Once") and self-attention is much weaker than the default.
    # Only rows past the early positions are touched.
    SINK_START = 4
    SINK_TARGET = 0.85
    for i in range(SINK_START, n):
        # Damp self-attention for these rows
        raw[i, i] *= 0.2
        # Make the first-token sink dominate the row at the target fraction
        rest = raw[i, 1:i + 1].sum()
        raw[i, 0] = max(raw[i, 0], rest * SINK_TARGET / (1.0 - SINK_TARGET))

    raw = apply_causal_mask(raw)
    mat = make_row_stochastic(raw)
    return tokens, mat
