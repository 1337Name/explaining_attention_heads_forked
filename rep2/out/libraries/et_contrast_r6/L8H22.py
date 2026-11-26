def predict_attention_map(sentence: str, tokenizer):
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    M = np.zeros((n, n), dtype=np.float64)

    def norm(t):
        return t.replace("\u2581", "").strip().lower()

    def raw(t):
        return t.replace("\u2581", "").strip()

    def is_content(t):
        return any(c.isalnum() for c in t)

    def is_boundary(t):
        return not is_content(t)

    norms = [norm(t) for t in tokens]
    raws = [raw(t) for t in tokens]

    SELF = 0.05
    BASE_SINK = 0.80
    BASE_PUNCT = 0.05
    BASE_INDUCT = 0.10

    REP_SINK = 0.35
    REP_INDUCT = 0.40
    FIRST_REPEAT_PUNCT = 0.30
    PUNCT_DECAY = 0.45

    def is_repeat_of(i, j):
        if not (is_content(norms[j]) and is_content(norms[i])):
            return False
        if norms[j] == norms[i]:
            return True
        # morphological / semantic relatives, only for longer content tokens
        if len(norms[i]) >= 3 and len(norms[j]) >= 3:
            return embedding_similarity(tokens, i, j, tokenizer) > 0.85
        return False

    for i in range(n):
        if i == 0:
            M[0, 0] = 1.0
            continue

        earlier = [j for j in range(1, i) if is_repeat_of(i, j)]
        capitalised = len(raws[i]) > 0 and raws[i][0].isupper() and i > 1
        repeated_entity = bool(earlier) and capitalised and is_content(norms[i])

        if repeated_entity:
            k = len(earlier)
            sink = REP_SINK
            punct_w = FIRST_REPEAT_PUNCT * (PUNCT_DECAY ** (k - 1))
            induct_w = REP_INDUCT
        else:
            sink, punct_w, induct_w = BASE_SINK, BASE_PUNCT, BASE_INDUCT

        M[i, 0] += sink
        M[i, i] += SELF

        # nearest earlier clause boundary
        for j in range(i - 1, 0, -1):
            if is_boundary(norms[j]):
                M[i, j] += punct_w
                break

        # induction: attend to what followed earlier occurrences; if that is
        # a boundary mark, also reach the content token after it
        if is_content(norms[i]):
            matches = [j for j in range(1, i - 1) if is_repeat_of(i, j) and j + 1 < i]
            if matches:
                matches.sort(reverse=True)
                w = np.array([0.5 ** r for r in range(len(matches))], dtype=np.float64)
                w = w / w.sum()
                for wj, j in zip(w, matches):
                    tgt = j + 1
                    if is_boundary(norms[tgt]) and tgt + 1 < i and is_content(norms[tgt + 1]):
                        M[i, tgt] += induct_w * wj * 0.4
                        M[i, tgt + 1] += induct_w * wj * 0.6
                    else:
                        M[i, tgt] += induct_w * wj

    M = apply_causal_mask(M)
    M = make_row_stochastic(M)
    return tokens, M
