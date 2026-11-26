def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    M = np.zeros((n, n), dtype=np.float64)

    def norm_tok(t):
        return t.replace("\u0120", "").replace("\u010a", "").strip().lower()

    norm = [norm_tok(t) for t in tokens]

    # Special-case handler parameters (only used for tokens at position >= 4).
    # Real attention in this head is dominated by a sink on the first token
    # (~0.8 of mass), while same-word / punctuation edges are much weaker than
    # the original code predicted.
    SINK_BOOST = 2.0    # extra first-token mass for later positions
    REPEAT_SCALE = 0.25  # damping for repeat / punctuation-to-punctuation edges

    for i in range(n):
        w = np.zeros(i + 1)
        if i < 4:
            # Early tokens ("Once upon a time") nearly all attend to the first token
            w[0] += 3.0
            w[i] += 0.1
        else:
            # Attention sink on the first token
            w[0] += 0.4
            # NEW: strong late-context sink on the first token
            w[0] += SINK_BOOST
            # Self-attention
            w[i] += 0.15
            # Weak previous-token component
            if i - 1 >= 0:
                w[i - 1] += 0.05
            # Same-word / morphological repeats (damped in the sink regime)
            for j in range(i):
                if norm[j] and norm[j] == norm[i]:
                    w[j] += 0.2 * REPEAT_SCALE
                elif norm[j] and norm[i] and (
                    norm[j].startswith(norm[i][:4]) or norm[i].startswith(norm[j][:4])
                ) and min(len(norm[i]), len(norm[j])) >= 4:
                    w[j] += 0.08 * REPEAT_SCALE
            # Punctuation tokens attend to earlier sentence-final punctuation (damped)
            if tokens[i].strip("\u0120") in {".", "!", "?", ","}:
                for j in range(i):
                    if tokens[j].strip("\u0120") in {".", "!", "?", ","}:
                        w[j] += 0.05 * REPEAT_SCALE
        # Small diffuse background over the causal context
        w += 0.01
        M[i, : i + 1] = w

    M = make_row_stochastic(apply_causal_mask(M))
    return tokens, M
