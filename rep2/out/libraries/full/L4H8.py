def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    if n == 0:
        return tokens, np.zeros((0, 0))

    M = np.zeros((n, n), dtype=np.float64)

    # Positional components: strong attention-sink on the first token,
    # self-attention, and a weaker previous-token edge.
    for i in range(n):
        M[i, 0] += 0.45
        M[i, i] += 0.15
        if i >= 1:
            M[i, i - 1] += 0.08

    # Discourse anchor: many queries attend to the "day" token (as in "One day").
    # Also attend to the narrative-time tokens that act as event anchors.
    anchor_words = {"day", "time", "morning", "night"}
    anchors = [j for j, t in enumerate(tokens)
               if t.lstrip("\u0120").lower() in anchor_words]
    for i in range(n):
        for j in anchors:
            if j < i:
                M[i, j] += 0.10 / max(1, len(anchors))

    # Sentence-boundary attention: content tokens look back to the most recent
    # period (sentence start), mirroring the observed '.'-directed edges.
    periods = [j for j, t in enumerate(tokens) if t.strip("\u0120") in (".", "!", "?")]
    for i in range(n):
        prev_b = [j for j in periods if j < i]
        if prev_b:
            M[i, prev_b[-1]] += 0.06

    # Weak semantic / lexical relatedness to earlier tokens (embedding similarity),
    # capturing edges like 'thank'->'please', 'pig'->'pig', 'Jimmy'-like repeats.
    for i in range(n):
        for j in range(i):
            sim = embedding_similarity(tokens, i, j, tokenizer)
            if sim > 0.3:
                M[i, j] += 0.05 * sim

    # Diffuse causal floor so the distribution is not too peaked elsewhere.
    for i in range(n):
        M[i, : i + 1] += 0.01

    M = apply_causal_mask(M)
    M = make_row_stochastic(M)

    # Special case: story openers ("Once upon a time ...") where the head
    # routes most attention from every later token to the first token
    # (the 'Once' sink), and the self/near-diagonal mass is much weaker
    # than the positional defaults predict. Fires only for this pattern.
    norm = [t.lstrip("\u0120").lower() for t in tokens]
    if n > 1 and norm[0] == "once" and "upon" in norm[:3]:
        alpha = 0.6  # extra mass routed to the first-token sink
        for i in range(1, n):
            row = M[i] * (1.0 - alpha)
            row[0] += alpha
            M[i] = row

    M = apply_causal_mask(M)
    M = make_row_stochastic(M)
    return tokens, M
