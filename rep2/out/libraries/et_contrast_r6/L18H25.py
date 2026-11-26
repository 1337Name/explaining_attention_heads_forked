def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    clean = [t.lstrip("\u2581").lower() for t in tokens]
    M = np.zeros((n, n), dtype=np.float64)

    # Baseline: strong attention sink on <s>, weak diffuse attention to earlier tokens
    for i in range(n):
        M[i, 0] += 0.85
        M[i, : i + 1] += 0.15 / (i + 1)

    # Lookup behaviour for the final query: "... Box X contains the"
    # Identify the queried box identifier (token two before the final token)
    if n >= 4:
        letter = clean[n - 2]
        target = None
        for j in range(1, n - 3):
            if clean[j] == letter and clean[j - 1] == "box":
                # walk back over "Box", "in", "is" to the item noun
                k = j - 1
                while k > 0 and clean[k] in ("box", "in", "is"):
                    k -= 1
                target = k
        if target is not None:
            last = n - 1
            row = np.zeros(n, dtype=np.float64)
            row[0] = 0.5
            row[target] += 0.3
            row[: last + 1] += 0.2 / (last + 1)
            M[last] = row

    M = apply_causal_mask(M)
    M = make_row_stochastic(M)
    return tokens, M
