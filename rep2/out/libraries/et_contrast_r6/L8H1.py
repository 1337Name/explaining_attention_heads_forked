def predict_attention_map(sentence: str, tokenizer):
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)

    def clean(t):
        return t.replace("\u2581", "").strip()

    def is_punct(t):
        s = clean(t)
        return len(s) == 0 or all(not c.isalnum() for c in s)

    def is_key(t):
        # Label-like tokens: capitalized or numeric alphanumeric words
        s = clean(t)
        return len(s) > 0 and s.isalnum() and (s[0].isupper() or s.isdigit())

    M = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        if i == 0:
            M[0, 0] = 1.0
            continue

        # Default: nearly all mass to the BOS/sink token
        M[i, 0] += 1.0

        if not is_key(tokens[i]) or i < 2:
            continue

        # Induction-style matches: an earlier occurrence of this token that was
        # preceded by the same token, so the context repeats. Copy the token
        # that followed it, but only if that continuation is not punctuation.
        conts = []
        for j in range(2, i):
            if clean(tokens[j]) == clean(tokens[i]) and \
               clean(tokens[j - 1]) == clean(tokens[i - 1]) and \
               not is_punct(tokens[j + 1]):
                conts.append(j + 1)
        k = len(conts)
        if k == 0:
            continue

        # Copy strength grows with the number of repeated contexts, saturating
        copy_total = 0.5 * k / (k + 1)
        M[i, 0] -= copy_total
        for c in conts:
            M[i, c] += copy_total / k

    M = apply_causal_mask(M)
    return tokens, make_row_stochastic(M)
