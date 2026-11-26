def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    boundary_set = {".", ",", "!", "?", "\u0120and", "\u0120but"}
    is_boundary = np.array([t in boundary_set for t in tokens], dtype=bool)

    S = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        # Background / sink on the first token
        S[i, 0] += 0.5
        # Small uniform background over the causal prefix
        S[i, : i + 1] += 0.01
        # Clause-boundary attraction, with recency decay
        for j in range(i):
            if is_boundary[j]:
                dist = i - j
                S[i, j] += 1.0 * (0.85 ** (dist - 1))
        # Previous-token attention
        if i >= 1:
            S[i, i - 1] += 0.2
        # Self-attention
        S[i, i] += 0.15

        # --- Special-case handler 1: long-context sink damping ---
        # The first-token sink is much weaker than the base rule predicts
        # once the sentence is past its opening clause.
        if i >= 8:
            S[i, 0] -= 0.35

        # --- Special-case handler 2: boundary / repeated-token self and
        # duplicate-token attention (e.g. '.'->'.', ','->',', 'and'->'and')
        if is_boundary[i]:
            S[i, i] += 0.3
            for j in range(i - 1, -1, -1):
                if tokens[j] == tokens[i]:
                    S[i, j] += 0.3 * (0.85 ** (i - j - 1))
                    break

        # --- Special-case handler 3: clause-initial tokens look back at the
        # boundary that opened their clause more strongly
        if i >= 1 and is_boundary[i - 1]:
            S[i, i - 1] += 0.5

    S = apply_causal_mask(S)
    M = make_row_stochastic(S)
    return tokens, M
