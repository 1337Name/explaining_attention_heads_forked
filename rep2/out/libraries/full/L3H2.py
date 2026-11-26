def predict_attention_map(sentence: str, tokenizer):
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    M = np.zeros((n, n), dtype=np.float64)

    # Map each spaCy word to the last model token covering it (for head lookup).
    head_map = {}
    try:
        doc = spacy_parse(sentence)
        s2t = align_spacy_to_tokens(sentence, tokens, tokenizer)
        for k, tok in enumerate(doc):
            cover = s2t[k] if k < len(s2t) else []
            if cover:
                head_map[k] = max(cover)
        # token-level head: for model token i, the head of its first spaCy word
        t2s = align_tokens_to_spacy(sentence, tokens, tokenizer)
    except Exception:
        doc, t2s = None, [[] for _ in tokens]

    # Determiners that the head tends to pick up from a short distance back
    _DET = {"a", "an", "the", "some", "my", "his", "her", "its", "their", "this", "that"}
    _DET_WINDOW = 4   # look back up to 4 tokens
    _DET_WEIGHT = 0.40

    for i in range(n):
        # Positional components: self, first token, previous token
        M[i, i] += 0.15
        M[i, 0] += 0.15
        if i > 0:
            M[i, i - 1] += 0.50
        if i > 1:
            M[i, i - 2] += 0.05

        # Syntactic component: attend to the dependency head if it precedes i
        if doc is not None and t2s[i]:
            h = doc[t2s[i][0]].head.i
            j = head_map.get(h, None)
            if j is not None and j < i:
                M[i, j] += 0.20

        # Determiner component: attend to the most recent determiner that sits
        # 2.._DET_WINDOW tokens back (skip i-1, which is already covered above)
        for j in range(i - 2, max(-1, i - 1 - _DET_WINDOW), -1):
            word = tokens[j].lstrip("\u0120").lower()
            if word in _DET:
                M[i, j] += _DET_WEIGHT
                break

    return list(tokens), make_row_stochastic(apply_causal_mask(M))
