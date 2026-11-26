def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    if n == 0:
        return tokens, np.zeros((0, 0))

    # Clean token strings (strip GPT-2 space marker) for shape checks
    clean = [t.replace("\u0120", "").strip() for t in tokens]

    M = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        # Dominant behavior: near-total attention sink on the first token.
        M[i, 0] = 1.0

        if i == 0 or not clean[i]:
            continue

        # Residual behavior: very small attention to earlier tokens that
        # repeat the current token or are close in embedding space with the
        # same capitalization shape. Weights are two orders of magnitude below
        # the sink, so they only nudge the distribution.
        for j in range(1, i):
            if not clean[j]:
                continue
            if clean[j].lower() == clean[i].lower():
                M[i, j] += 0.02
            else:
                sim = embedding_similarity(tokens, i, j, tokenizer)
                same_shape = clean[j][:1].isupper() == clean[i][:1].isupper()
                if sim > 0.3 and same_shape:
                    M[i, j] += 0.005 * sim

    M = apply_causal_mask(M)
    M = make_row_stochastic(M)
    return tokens, M
