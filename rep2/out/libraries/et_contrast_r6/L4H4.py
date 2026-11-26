def predict_attention_map(sentence: str, tokenizer):
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    M = np.zeros((n, n), dtype=np.float64)
    if n == 0:
        return tokens, M
    # First token: self / sink
    M[0, 0] = 1.0

    # The sink (position 0) competes with earlier occurrences of the current
    # token. How strongly an earlier occurrence pulls attention depends on the
    # general shape of the token:
    #   - punctuation repeats are mostly ignored (sink dominates),
    #   - capitalized / entity-like repeats are copied strongly,
    #   - ordinary word repeats get a boost when the preceding token also
    #     matches (induction context), and a weak boost otherwise.
    SINK_W = 1.0
    PUNCT_CTX_W, PUNCT_W = 0.1, 0.05
    CAP_CTX_W, CAP_W = 1.0, 0.7
    WORD_CTX_W, WORD_W = 0.5, 0.15
    RESID = 0.05  # residual on embedding-similar tokens when nothing repeats

    def clean(t):
        return t.replace("\u2581", "").strip()

    def is_punct(t):
        s = clean(t)
        return s == "" or not any(ch.isalnum() for ch in s)

    def is_cap(t):
        s = clean(t)
        return len(s) > 0 and s[0].isupper()

    for i in range(1, n):
        raw = np.zeros(i + 1, dtype=np.float64)
        raw[0] = SINK_W
        cur, prev = tokens[i], tokens[i - 1]
        matches = [j for j in range(1, i) if tokens[j] == cur]

        if matches:
            for j in matches:
                same_ctx = (j - 1 >= 1) and (tokens[j - 1] == prev)
                if is_punct(cur):
                    w = PUNCT_CTX_W if same_ctx else PUNCT_W
                elif is_cap(cur):
                    w = CAP_CTX_W if same_ctx else CAP_W
                else:
                    w = WORD_CTX_W if same_ctx else WORD_W
                raw[j] += w
        elif i > 1 and not is_punct(cur):
            # No exact repeat: small residual spread over embedding-similar tokens
            sims = np.array([max(embedding_similarity(tokens, i, j, tokenizer), 0.0)
                             for j in range(1, i)])
            if sims.sum() > 0:
                raw[1:i] += RESID * sims / sims.sum()

        M[i, : i + 1] = raw

    M = apply_causal_mask(M)
    M = make_row_stochastic(M)
    return tokens, M
