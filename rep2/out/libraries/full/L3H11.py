def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    if n == 0:
        return tokens, np.zeros((0, 0))

    M = np.zeros((n, n), dtype=np.float64)

    # 1) Attention-sink behaviour: many tokens put mass on the first token.
    for i in range(n):
        M[i, 0] += 0.8

    # 2) Positional: self and immediately previous token.
    for i in range(n):
        M[i, i] += 0.4
        if i >= 1:
            M[i, i - 1] += 0.6

    # 3) Repeated tokens: attend to the most recent identical earlier token.
    for i in range(n):
        for j in range(i - 1, -1, -1):
            if tokens[j] == tokens[i]:
                M[i, j] += 0.5
                break

    # 4) Syntactic: attend to the spaCy head of the word covering the token.
    try:
        aligned = align_tokens_to_spacy(sentence, tokens, tokenizer)
        doc = spacy_parse(sentence)
        for i in range(n):
            if not aligned[i]:
                continue
            w = doc[aligned[i][0]]
            h = w.head.i
            cand = [t for t in range(n) if h in aligned[t]]
            if cand:
                j = min(cand)
                if j < i:
                    M[i, j] += 0.5
    except Exception:
        pass

    # 5) Special case: a function word / punctuation sitting between two tokens
    #    pulls attention past it to the word before it (the "i-2" bridge seen
    #    in under-predicted edges such as 'there'->'time', 'and'->'stopped',
    #    'the'->'day'). Only fires when this pattern is detected.
    try:
        FUNC_POS = {"DET", "ADP", "CCONJ", "SCONJ", "PART", "AUX", "PRON", "PUNCT"}
        aligned_f = align_tokens_to_spacy(sentence, tokens, tokenizer)
        doc_f = spacy_parse(sentence)

        def _pos_of(t):
            if not aligned_f[t]:
                return None
            return doc_f[aligned_f[t][0]].pos_

        for i in range(2, n):
            if _pos_of(i - 1) in FUNC_POS and _pos_of(i - 2) is not None:
                M[i, i - 2] += 0.5
    except Exception:
        pass

    M = apply_causal_mask(M)
    M = make_row_stochastic(M)
    return tokens, M
