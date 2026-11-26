def predict_attention_map(sentence: str, tokenizer):
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    M = np.zeros((n, n), dtype=np.float64)
    LATE_START = 8  # positions where self-attention collapses in the real head
    for i in range(n):
        late = i >= LATE_START
        # Attention sink on the first token (dominant in the examples)
        M[i, 0] += 0.5 if i > 0 else 0.0
        # Self-attention (strong on early tokens, weak on later content tokens)
        M[i, i] += 0.03 if late else 0.25
        # Previous-token component
        if i >= 1:
            M[i, i - 1] += 0.10
        # Two-back component (observed e.g. 'time'->'upon', 'was'->',')
        if late and i >= 2:
            M[i, i - 2] += 0.08
        # Weak diffuse attention over all earlier tokens
        M[i, : i + 1] += 0.05 / (i + 1)
    M = apply_causal_mask(M)
    M = make_row_stochastic(M)
    return tokens, M
