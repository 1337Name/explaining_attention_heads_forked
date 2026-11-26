def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    punct = {".", "!", "?", ",", '."', '!"', '?"'}
    clean = [t.replace("\u0120", "").strip() for t in tokens]

    M = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(i + 1):
            score = 0.0
            # Strong attention-sink on the first token
            if j == 0:
                score += 2.0
                # Opening tokens ("Once upon a time") nearly fully attend to BOS-like token
                if i <= 3:
                    score += 3.0
            # Self-attention
            if i == j:
                score += 1.0
            # Sentence-boundary punctuation attracts attention
            if clean[j] in punct:
                score += 0.8 if j < i else 0.3
            # Repeated tokens (same surface form earlier in text)
            if j != i and clean[j] == clean[i] and clean[i] != "":
                score += 0.5
            # Mild recency bias
            score += 0.4 * np.exp(-(i - j) / 8.0)
            M[i, j] = np.exp(score)

    M = apply_causal_mask(M)
    M = make_row_stochastic(M)

    # Added special case: past the opening tokens, the head puts most of its
    # mass on the first token (attention sink). Non-sink weights keep the
    # original relative pattern and share the remaining mass.
    SINK_MASS = 0.85
    for i in range(4, n):
        rest = M[i, 1:i + 1].sum()
        if rest > 0:
            M[i, 1:i + 1] *= (1.0 - SINK_MASS) / rest
            M[i, 0] = SINK_MASS
        else:
            M[i, :] = 0.0
            M[i, 0] = 1.0

    return tokens, M
