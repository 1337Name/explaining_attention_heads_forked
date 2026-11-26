def predict_attention_map(sentence: str, tokenizer):
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    M = np.zeros((n, n), dtype=np.float64)
    syn_hit = [False] * n  # records tokens that received a syntactic link

    # Positional components: first-token sink, self, previous token
    for i in range(n):
        M[i, 0] += 1.5
        M[i, i] += 1.0
        if i > 0:
            M[i, i - 1] += 1.0

    # Syntactic component: attend to the spaCy head of each token's word
    try:
        doc = spacy_parse(sentence)
        fwd = align_tokens_to_spacy(sentence, tokens, tokenizer)
        s2t = align_spacy_to_tokens(sentence, tokens, tokenizer)
        for i in range(n):
            if not fwd[i]:
                continue
            k = fwd[i][0]
            head_idx = doc[k].head.i
            if head_idx == k or head_idx >= len(s2t) or not s2t[head_idx]:
                continue
            j = s2t[head_idx][-1]
            if j <= i:
                M[i, j] += 1.0
                syn_hit[i] = True
            # Modifiers/adjectives and determiners tend to link to their nouns
            if doc[k].dep_ in ("amod", "det", "advmod", "compound"):
                M[i, min(j, i)] += 0.5
                syn_hit[i] = True
    except Exception:
        pass

    # Weak lexical-relatedness component (repeated/related words)
    for i in range(n):
        for j in range(i):
            if tokens[j] == tokens[i] and tokens[i] not in ("\u0120the", "."):
                M[i, j] += 0.5
            elif embedding_similarity(tokens, i, j, tokenizer) > 0.5:
                M[i, j] += 0.2

    # Special case: tokens with no syntactic link are dominated by the
    # first-token sink in the real head (real sink mass ~0.6-0.8 vs ~0.3 predicted)
    for i in range(1, n):
        if not syn_hit[i]:
            M[i, 0] += 2.0

    M = apply_causal_mask(M)
    M = make_row_stochastic(M)
    return tokens, M
