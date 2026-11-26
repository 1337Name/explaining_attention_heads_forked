def predict_attention_map(sentence: str, tokenizer):
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    M = np.zeros((n, n), dtype=np.float64)

    def core(t):
        return t.replace("\u2581", "").strip()

    cores = [core(t) for t in tokens]

    for i in range(n):
        # Default: attention sink on the first token
        M[i, 0] += 1.0
        c = cores[i]
        if i == 0 or not c:
            continue

        # Copy rule: capitalized / uppercase alphabetic token repeats an earlier one
        is_entity_shape = c.isalpha() and (c.isupper() or c[0].isupper())
        if is_entity_shape:
            prev = [j for j in range(1, i) if cores[j] == c]
            if prev:
                # Strongest weight on the most recent earlier occurrence
                M[i, prev[-1]] += 2.0

        # Repetition of "Box"-like tokens: attend to earlier identical tokens
        if c.lower() == "box":
            prev_box = [j for j in range(1, i) if cores[j].lower() == "box"]
            if prev_box:
                w = np.linspace(0.5, 1.0, len(prev_box))
                w = w / w.sum() * 1.0
                for j, wj in zip(prev_box, w):
                    M[i, j] += wj

    M = apply_causal_mask(M)
    M = make_row_stochastic(M)
    return tokens, M
