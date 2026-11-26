def predict_attention_map(sentence: str, tokenizer):
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    if n == 0:
        return tokens, np.zeros((0, 0))

    # Syntactic heads mapped to model-token indices
    doc = spacy_parse(sentence)
    fwd = align_tokens_to_spacy(sentence, tokens, tokenizer)  # model tok -> spacy toks
    spacy_to_model = align_spacy_to_tokens(sentence, tokens, tokenizer)  # spacy tok -> model toks

    head_model = [set() for _ in range(n)]
    for i in range(n):
        for k in fwd[i]:
            if k < len(doc):
                h = doc[k].head.i
                if h < len(spacy_to_model):
                    for j in spacy_to_model[h]:
                        if j < n and j != i:
                            head_model[i].add(j)

    M = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        # First-token sink (stronger for sentence-initial / final tokens)
        sink = 0.6
        if i > 0 and tokens[i - 1].strip("\u0120") in (".", "!", "?", '"'):
            sink = 0.9
        M[i, 0] += sink

        # Self and previous-token bias
        M[i, i] += 0.4
        if i >= 1:
            M[i, i - 1] += 0.5

        # Syntactic head attention (causal only)
        for j in head_model[i]:
            if j <= i:
                M[i, j] += 0.8

        # Lexical / embedding similarity to earlier tokens
        for j in range(i):
            sim = embedding_similarity(tokens, i, j, tokenizer)
            if sim > 0.3:
                M[i, j] += 0.5 * sim

    # Special case: function words / clause-boundary tokens route much of their
    # attention to the first token (the real head's BOS-like sink). Fires only
    # for these tokens; all other rows are unchanged.
    SINK_WORDS = {"the", "a", "an", ",", ".", "!", "?", '"', "was", "for",
                  "and", "time", "day", "to", "of", "in"}
    for i in range(3, n):
        w = tokens[i].strip("\u0120").lower()
        if w in SINK_WORDS:
            M[i, 0] += 1.0

    M = apply_causal_mask(M)
    # Sharpen slightly to mimic the peaked distribution seen in the examples
    M = np.power(np.maximum(M, 0.0), 1.5)
    M = apply_causal_mask(M)
    return tokens, make_row_stochastic(M)
