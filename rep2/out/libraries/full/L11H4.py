def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    punct = {".", ",", "!", "?"}

    # Precompute which keys are punctuation (strip GPT2 space marker)
    is_punct = [tokens[j].lstrip("\u0120") in punct for j in range(n)]

    M = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(i + 1):
            s = 0.1                      # small uniform baseline
            if j == 0:
                s += 3.0                 # attention sink on first token
            if j == i:
                s += 0.5                 # self-attention / diagonal
            if is_punct[j]:
                s += 0.6                 # punctuation keys attract attention
            if 0 < i - j <= 2:
                s += 0.2                 # slight local/previous-token bias
            M[i, j] = s

    # --- Special-case handler: stronger first-token sink in longer contexts ---
    # Real head puts ~0.6 of each mid/late row on token 0, while the original
    # sink term is diluted by the growing row sum. Also, diagonal/punctuation
    # self-attention is over-predicted in these rows.
    SINK_TARGET_RATIO = 1.5   # sink mass ~= 1.5 x mass on all other keys (~60% share)
    DIAG_DAMP = 0.15
    MIN_CONTEXT = 4
    for i in range(MIN_CONTEXT, n):
        M[i, i] = max(M[i, i] - DIAG_DAMP, 0.1)
        rest = M[i, 1:i + 1].sum()
        target = SINK_TARGET_RATIO * rest
        if M[i, 0] < target:
            M[i, 0] = target

    M = apply_causal_mask(M)
    return tokens, make_row_stochastic(M)
