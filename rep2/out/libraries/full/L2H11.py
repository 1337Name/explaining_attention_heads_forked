def predict_attention_map(sentence: str, tokenizer):
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    S = np.full((n, n), 0.01, dtype=np.float64)  # small diffuse baseline

    # Normalized surface forms for matching repeated/related words
    norm = [t.replace("\u0120", "").lower() for t in tokens]

    for i in range(n):
        # Attention sink on the first token, strongest for the opening tokens
        S[i, 0] += 0.6 if i < 4 else 0.05

        # Self-attention
        S[i, i] += 0.3

        # Previous-token attention
        if i >= 1:
            S[i, i - 1] += 0.15

        for j in range(i):
            # Earlier occurrences of the same word attract attention
            if norm[j] and norm[j] == norm[i]:
                S[i, j] += 0.4
            # Mild preference for earlier content-like tokens sharing
            # a morphological stem (prefix overlap)
            elif len(norm[i]) > 3 and len(norm[j]) > 3 and (
                norm[i][:4] == norm[j][:4]
            ):
                S[i, j] += 0.1

    # Special case: in longer inputs the head behaves as a strong first-token
    # sink. Real attention to token 0 stays high (~0.6-0.8) across rows, while
    # self-attention and repeated-word/stem matches are much weaker.
    if n >= 10:
        for i in range(1, n):
            # Boost the sink on token 0 for all later rows
            S[i, 0] += 0.6
            # Damp self-attention toward the real (~0.07) level
            S[i, i] = max(S[i, i] - 0.25, 0.01)
            # Damp non-sink off-diagonal links (repeats / stems / previous token)
            for j in range(1, i):
                S[i, j] *= 0.5

    S = apply_causal_mask(S)
    S = make_row_stochastic(S)
    return tokens, S
