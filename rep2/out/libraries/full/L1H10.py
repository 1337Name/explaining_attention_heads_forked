def predict_attention_map(sentence: str, tokenizer):
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    # Normalize token strings for repeated-content matching (e.g. "corn" -> "corn")
    clean = [t.lstrip("\u0120").lower() for t in tokens]
    M = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(i + 1):
            d = i - j
            # Baseline diffuse attention
            w = 0.02
            # Recency decay: strongest on nearby / previous tokens
            w += 0.3 * np.exp(-d / 3.0)
            # Self-attention
            if d == 0:
                w += 0.2
            # Attention sink on first token
            if j == 0:
                w += 0.15
            # Repeated content words attend to each other
            if d > 0 and clean[i] == clean[j] and clean[i].isalpha():
                w += 0.15
            M[i, j] = w
    M = apply_causal_mask(M)
    M = make_row_stochastic(M)
    return tokens, M
