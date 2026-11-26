def predict_attention_map(sentence: str, tokenizer):
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    M = np.zeros((n, n), dtype=np.float64)

    def clean(t):
        return t.replace("\u2581", "").replace("Ġ", "").strip()

    cl = [clean(t) for t in tokens]
    low = [c.lower() for c in cl]
    # Shape classes: short all-caps tokens behave as "label" symbols.
    is_label = [len(c) == 1 and c.isalpha() and c.isupper() for c in cl]
    is_word = [len(c) > 0 and c.isalpha() for c in cl]

    for i in range(n):
        if i == 0:
            M[i, 0] = 1.0
            continue

        # Base: strong sink on BOS, small local bias to previous token.
        M[i, 0] += 0.80
        M[i, i - 1] += 0.03

        # Repetition: a word attends to earlier occurrences of the same word.
        if is_word[i]:
            reps = [j for j in range(1, i) if is_word[j] and low[j] == low[i]]
            if reps:
                for j in reps:
                    M[i, j] += 0.12 / len(reps)

        # Label-shaped queries attend to earlier label-shaped tokens,
        # weighted by embedding similarity (softmax-like).
        if is_label[i]:
            cands = [j for j in range(1, i) if is_label[j]]
            if cands:
                sims = np.array([max(embedding_similarity(tokens, i, j, tokenizer), 0.0)
                                 for j in cands])
                w = np.exp(sims * 3.0)
                w = w / w.sum()
                for j, wj in zip(cands, w):
                    M[i, j] += 0.10 * wj

        # Small diffuse mass over all earlier tokens.
        M[i, : i + 1] += 0.02 / (i + 1)

    M = apply_causal_mask(M)
    M = make_row_stochastic(M)
    return tokens, M
