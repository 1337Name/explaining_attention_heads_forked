def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    punct = {".", ",", "!", "?", '!"', '."', ',"'}

    # Raw score matrix: positional sink + self + repeats + punctuation + recency
    scores = np.full((n, n), -np.inf, dtype=np.float64)
    for i in range(n):
        for j in range(i + 1):
            s = 0.0
            # Strong attention-sink on the first token
            if j == 0:
                s += 3.0
            # Self-attention
            if j == i:
                s += 1.5
            # Attend to earlier identical tokens (copy-like behavior)
            if j < i and tokens[j] == tokens[i]:
                s += 1.0
            # Sentence-boundary / punctuation tokens get a moderate share
            if tokens[j] in punct:
                s += 0.5
            # Mild recency preference
            s += -0.15 * (i - j)
            scores[i, j] = s

    # Softmax over the causal prefix of each row
    m = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        row = scores[i, : i + 1]
        row = row - row.max()
        e = np.exp(row)
        m[i, : i + 1] = e / e.sum()

    # Special case: the real head routes most mass from later tokens to the
    # first token (attention sink), and the original over-weights self-attention
    # and punctuation. For rows past the first two tokens, reassign the bulk of
    # the mass to position 0 and keep only a small residual distributed over the
    # other tokens, with self-attention strongly damped.
    SINK_MASS = 0.85
    SELF_DAMP = 0.1
    for i in range(2, n):
        rest = m[i, 1 : i + 1].copy()
        # Damp self-attention in the residual
        rest[-1] *= SELF_DAMP
        rest_sum = rest.sum()
        new_row = np.zeros(i + 1, dtype=np.float64)
        if rest_sum <= 0:
            new_row[0] = 1.0
        else:
            new_row[0] = SINK_MASS
            new_row[1:] = (1.0 - SINK_MASS) * rest / rest_sum
        m[i, : i + 1] = new_row

    mat = apply_causal_mask(m)
    mat = make_row_stochastic(mat)
    return tokens, mat
