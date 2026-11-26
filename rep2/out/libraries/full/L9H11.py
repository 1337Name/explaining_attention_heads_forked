def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    if n == 0:
        return tokens, np.zeros((0, 0))

    # Identify sentence-ending punctuation tokens (GPT-2 BPE: '.', '!', '?')
    is_end = np.array([t.lstrip("\u0120").strip() in {".", "!", "?"} for t in tokens])

    # Identify plain content-ish tokens (alphabetic words), weakly attended
    is_word = np.array([t.lstrip("\u0120").isalpha() for t in tokens])

    M = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        # Attention sink on the first token (dominant pattern)
        M[i, 0] += 1.0
        # Self-attention
        M[i, i] += 0.3
        # Previous-token attention
        if i - 1 >= 0:
            M[i, i - 1] += 0.1
        # Attention to sentence-ending punctuation (most recent ones are favored)
        ends = [j for j in range(i) if is_end[j]]
        for rank, j in enumerate(reversed(ends)):
            M[i, j] += 0.5 * (0.7 ** rank)
        # Content words attend a bit more to punctuation than to other tokens
        if is_word[i] and not is_end[i]:
            for j in range(i):
                if is_end[j]:
                    M[i, j] += 0.05
        # Small uniform background over the causal prefix
        M[i, : i + 1] += 0.01

    # Special case: sink-dominated regime. When the text contains sentence-ending
    # punctuation, the head concentrates most mass on the first token and only
    # weakly attends to everything else. Punctuation attention is strongly
    # over-predicted by the generic rules, so we rescale the rows: the sink gets
    # a large fixed share, and the remaining share is distributed over the
    # causal prefix using the original relative weights.
    if n > 1 and is_end.any():
        SINK_SHARE = 0.85
        for i in range(1, n):
            rest = M[i, 1 : i + 1].copy()
            s = rest.sum()
            if s > 0:
                rest = rest / s * (1.0 - SINK_SHARE)
            else:
                rest = np.full(i, (1.0 - SINK_SHARE) / i)
            M[i, 0] = SINK_SHARE
            M[i, 1 : i + 1] = rest
            M[i, i + 1 :] = 0.0

    M = apply_causal_mask(M)
    M = make_row_stochastic(M)
    return tokens, M
