def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    if n == 0:
        return tokens, np.zeros((0, 0))

    # Linguistic features: which model tokens fall on nouns / proper nouns
    doc = spacy_parse(sentence)
    align = align_tokens_to_spacy(sentence, tokens, tokenizer)
    is_noun = np.zeros(n, dtype=bool)
    for ti, sids in enumerate(align):
        for si in sids:
            if si < len(doc) and doc[si].pos_ in ("NOUN", "PROPN"):
                is_noun[ti] = True

    def norm(t):
        return t.replace("\u2581", "").lower()

    norm_tokens = [norm(t) for t in tokens]

    SINK = 0.93       # attention sink on the first token (dominant default)
    SELF = 0.03       # residual self-attention
    RETRIEVE = 0.04   # mass available for content retrieval

    M = np.zeros((n, n), dtype=np.float64)
    M[0, 0] = 1.0

    for i in range(1, n):
        cur, prev = norm_tokens[i], norm_tokens[i - 1]

        # Induction-style match: an earlier occurrence p where the same
        # bigram (tokens[p-1], tokens[p]) repeats the current bigram
        # (prev, cur). Nouns shortly before that earlier occurrence are
        # the candidates to retrieve, closer nouns weighted more.
        cand = np.zeros(n)
        for p in range(1, i - 1):
            if norm_tokens[p] == cur and norm_tokens[p - 1] == prev:
                for j in range(max(0, p - 6), p - 1):
                    if is_noun[j]:
                        cand[j] += 1.0 / (p - j)

        M[i, 0] += SINK
        M[i, i] += SELF
        if cand.sum() > 0:
            M[i, :] += RETRIEVE * cand / cand.sum()
        else:
            M[i, i] += RETRIEVE

    M = apply_causal_mask(M)
    return tokens, make_row_stochastic(M)
