def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    M = np.zeros((n, n), dtype=np.float64)

    def word(t):
        return t.replace("\u2581", "")

    def is_capitalized_word(t):
        # token shape: alphabetic and capitalized (names, labels, proper nouns)
        s = word(t)
        return s.isalpha() and s[:1].isupper()

    for i in range(n):
        if i == 0:
            M[0, 0] = 1.0
            continue

        row = np.zeros(n, dtype=np.float64)

        # earlier occurrences of the same token (exact match), most recent first
        prev_occ = [k for k in range(i - 1, -1, -1) if tokens[k] == tokens[i]]

        if is_capitalized_word(tokens[i]) and prev_occ:
            # induction: copy what followed earlier occurrences of this token.
            # the most recent occurrence gets the most weight (geometric decay).
            row[0] = 0.35
            row[i - 1] += 0.10
            weights = np.array([0.5 ** r for r in range(len(prev_occ))])
            weights /= weights.sum()
            for w, j in zip(weights, prev_occ):
                row[j + 1] += 0.55 * w   # j + 1 <= i always holds
        else:
            # default: attention sink on <s> with small residual on previous token
            row[0] = 0.95
            row[i - 1] += 0.05

        M[i] = row

    M = apply_causal_mask(M)
    M = make_row_stochastic(M)
    return tokens, M
