def predict_attention_map(sentence: str, tokenizer):
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    if n == 0:
        return tokens, np.zeros((0, 0))

    doc = spacy_parse(sentence)
    # model-token indices covering each spaCy token
    spacy_to_tok = align_spacy_to_tokens(sentence, tokens, tokenizer)

    # for each model token, set of model tokens covering its spaCy syntactic head
    head_set = [set() for _ in range(n)]
    for w in doc:
        if w.i >= len(spacy_to_tok):
            continue
        h = w.head.i
        if h == w.i or h >= len(spacy_to_tok):
            continue
        for ti in spacy_to_tok[w.i]:
            for tj in spacy_to_tok[h]:
                head_set[ti].add(tj)

    def norm(t):
        return t.lstrip("\u0120").lower()

    M = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(i + 1):
            s = 0.02
            # first-token sink, strongest for the opening tokens
            if j == 0:
                s += 0.30 if i <= 4 else 0.05
            # self attention
            if j == i:
                s += 0.15
            # previous-token bias
            if i > 0 and j == i - 1:
                s += 0.03
            # repeated word (copy-like attention)
            if j != i and norm(tokens[j]) == norm(tokens[i]):
                s += 0.20
            # syntactic head attention
            if j in head_set[i]:
                s += 0.10
            # embedding-similarity bias
            if j != i:
                s += 0.10 * max(0.0, embedding_similarity(tokens, i, j, tokenizer))

            # special case: in later positions the head mostly sinks onto the
            # first token; damp the lateral biases and boost the sink
            if i > 4:
                if j == 0:
                    s += 0.60
                else:
                    s *= 0.10

            M[i, j] = s

    M = apply_causal_mask(M)
    M = make_row_stochastic(M)
    return tokens, M
