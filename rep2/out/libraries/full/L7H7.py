def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    if n == 0:
        return tokens, np.zeros((0, 0))

    M = np.zeros((n, n), dtype=np.float64)

    # 1) Positional components: first-token sink, self, previous token.
    for i in range(n):
        M[i, 0] += 1.0
        M[i, i] += 0.6
        if i > 0:
            M[i, i - 1] += 0.3

    # 2) Punctuation / sentence-boundary keys receive extra weight.
    boundary = np.zeros(n)
    for j, t in enumerate(tokens):
        clean = t.replace("\u0120", "").strip()
        if clean in {".", ",", "!", "?"}:
            boundary[j] = 1.0
    for i in range(n):
        M[i, : i + 1] += 0.3 * boundary[: i + 1]

    # 3) Syntactic component: attend to the model token covering the spaCy head.
    try:
        doc = spacy_parse(sentence)
        fwd = align_tokens_to_spacy(sentence, tokens, tokenizer)
        back = align_spacy_to_tokens(sentence, tokens, tokenizer)
        for i in range(n):
            for k in fwd[i]:
                if k >= len(doc):
                    continue
                h = doc[k].head.i
                if h == k or h >= len(back):
                    continue
                for hj in back[h]:
                    if hj < i:
                        M[i, hj] += 0.4
    except Exception:
        pass

    # 4) Lexical-relatives component: attend to earlier, embedding-similar tokens.
    for i in range(n):
        for j in range(i):
            if tokens[j] == tokens[i]:
                M[i, j] += 0.5
            else:
                sim = embedding_similarity(tokens, i, j, tokenizer)
                if sim > 0.6:
                    M[i, j] += 0.3 * sim

    # 5) Special case: on longer passages the head is dominated by the
    #    first-token sink, and self-attention is much weaker than predicted.
    #    Only fires for n > 8; short inputs keep the default behavior.
    if n > 8:
        for i in range(1, n):
            M[i, i] *= 0.1      # real self-attention is near zero
            M[i, 0] += 10.0     # strong sink on the first token

    M = apply_causal_mask(M)
    M = make_row_stochastic(M)
    return tokens, M
