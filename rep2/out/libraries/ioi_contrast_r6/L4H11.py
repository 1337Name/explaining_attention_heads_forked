def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    m = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        if i == 0:
            # First token attends to itself
            m[0, 0] = 1.0
        else:
            # Every other token attends to the immediately preceding token
            m[i, i - 1] = 1.0
    m = apply_causal_mask(m)
    m = make_row_stochastic(m)
    return tokens, m
