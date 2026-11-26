def predict_attention_map(sentence: str, tokenizer):
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    m = np.zeros((n, n), dtype=np.float64)
    if n == 0:
        return tokens, m
    # First token attends to itself
    m[0, 0] = 1.0
    # Every other token attends primarily to the previous token
    for i in range(1, n):
        m[i, i - 1] = 1.0
    m = apply_causal_mask(m)
    m = make_row_stochastic(m)
    return tokens, m
