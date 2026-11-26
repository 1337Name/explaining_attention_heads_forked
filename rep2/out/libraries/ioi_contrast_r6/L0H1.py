def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    norm = [t.replace("\u0120", "").lower() for t in tokens]
    m = np.zeros((n, n), dtype=np.float64)

    for i in range(n):
        if i == 0:
            m[i, 0] = 1.0
            continue
        # earlier positions holding the same token (repetition)
        matches = [j for j in range(i) if norm[j] == norm[i] and norm[i] != ""]
        if matches:
            # split weight between self and earlier copies
            m[i, i] += 0.5
            share = 0.5 / len(matches)
            for j in matches:
                m[i, j] += share
        else:
            # default: mostly self, some previous token, a little on first token
            m[i, i] += 0.93
            m[i, i - 1] += 0.05
            m[i, 0] += 0.02

    m = apply_causal_mask(m)
    m = make_row_stochastic(m)
    return tokens, m
