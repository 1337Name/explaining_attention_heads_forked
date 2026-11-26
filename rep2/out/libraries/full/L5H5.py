def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    M = np.zeros((n, n), dtype=np.float64)

    punct = {".", "!", "?"}
    is_period = [t.replace("\u0120", "").strip() in punct for t in tokens]
    # Tokens with a clear lexical repeat (cheap string check)
    clean = [t.replace("\u0120", "").strip().lower() for t in tokens]

    for i in range(n):
        w = np.full(i + 1, 0.01)  # small diffuse background over the causal prefix

        # Attention sink on the first token (dominant in examples)
        w[0] += 2.0

        # Sentence boundaries: content tokens attend to earlier periods
        for j in range(i):
            if is_period[j]:
                w[j] += 0.6

        # Self and previous-token attention
        w[i] += 0.5
        if i >= 1:
            w[i - 1] += 0.3

        # Same-word / morphological relatives get a boost
        for j in range(i):
            if clean[j] and clean[j] == clean[i] and j != 0:
                w[j] += 0.8
            elif j != 0 and clean[j] and clean[i] and (
                clean[j].startswith(clean[i][:4]) or clean[i].startswith(clean[j][:4])
            ) and min(len(clean[i]), len(clean[j])) >= 4:
                w[j] += 0.2

        # Periods attend mostly to the start of the sentence/previous period
        if is_period[i] and i >= 1:
            prev_periods = [j for j in range(i) if is_period[j]]
            if prev_periods:
                w[prev_periods[-1]] += 0.5

        # --- Special case: sink-dominated regime -------------------------
        # Real head sends most mass to the first token for non-initial
        # tokens, with little same-word or period-to-period attention.
        # Fires only for i >= 1 with a non-empty token.
        if i >= 1 and clean[i]:
            w_s = np.zeros(i + 1)
            w_s[0] = 0.80                      # dominant sink
            prev_periods = [j for j in range(i) if is_period[j]]
            if not is_period[i] and prev_periods:
                w_s[prev_periods[-1]] += 0.10  # sentence-boundary pull
            else:
                w_s[i - 1] += 0.10             # previous-token pull
            w_s[i] += 0.02                     # weak self-attention
            # Keep a small share of the original diffuse background
            w_s += 0.01 * w / w.sum()
            w = w_s

        M[i, : i + 1] = w

    M = apply_causal_mask(M)
    M = make_row_stochastic(M)
    return tokens, M
