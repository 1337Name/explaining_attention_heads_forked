def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    if n == 0:
        return tokens, np.zeros((0, 0))

    # Special-case detector: sentence-initial sink pattern.
    # Fires when the text opens with a bare (non-space-prefixed) word, as in
    # "Once upon a time, ...". In these cases the real head sends a large share
    # of mass to token 0 and only a small share to the token itself.
    sink_pattern = n >= 4 and not tokens[0].startswith("\u0120")
    sink_extra = 2.5 if sink_pattern else 0.0      # extra first-token sink mass
    self_scale = 0.35 if sink_pattern else 1.0     # damp over-predicted self-attention

    # Base logits: first-token sink, self-attention, previous-token,
    # and a mild exponentially decaying local-window component.
    M = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(i + 1):
            s = 0.0
            if j == 0:
                s += 2.0 + (sink_extra if i > 0 else 0.0)  # first-token sink
            if j == i:
                s += 1.5 * (self_scale if i > 0 else 1.0)  # self-attention
            if j == i - 1:
                s += 0.8          # previous-token
            s += 0.3 * np.exp(-(i - j) / 8.0)  # diffuse local context
            M[i, j] = s

    # Semantic/morphological relatedness in embedding space, for j < i.
    for i in range(n):
        for j in range(i):
            sim = embedding_similarity(tokens, i, j, tokenizer)
            if sim > 0:
                M[i, j] += 1.5 * sim

    M = apply_causal_mask(M)
    return tokens, make_row_stochastic(M)
