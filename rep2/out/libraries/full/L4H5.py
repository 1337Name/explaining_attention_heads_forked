def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    if n == 0:
        return tokens, np.zeros((0, 0))

    doc = spacy_parse(sentence)
    align = align_tokens_to_spacy(sentence, tokens, tokenizer)

    # Map each model token to its primary spaCy token index (or -1)
    tok2sp = [sids[0] if sids else -1 for sids in align]

    M = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        # Positional components
        M[i, :i + 1] += 0.02
        for j in range(i + 1):
            M[i, j] += 0.10 * np.exp(-(i - j) / 3.0)
        # Attention sink to first token (strong in examples)
        M[i, 0] += 0.30
        # Self attention
        M[i, i] += 0.10
        # Previous token
        if i - 1 >= 0:
            M[i, i - 1] += 0.15

        si = tok2sp[i]
        if si < 0 or si >= len(doc):
            continue
        w = doc[si]

        # Syntactic: attend to syntactic head if it lies to the left
        for j in range(i):
            sj = tok2sp[j]
            if sj < 0 or sj >= len(doc):
                continue
            wj = doc[sj]
            if w.head.i == sj and sj != si:
                M[i, j] += 0.30
            # Noun attends to its modifiers (determiners / adjectives) on the left
            if w.pos_ in ("NOUN", "PROPN", "PRON") and wj.head.i == si \
                    and wj.dep_ in ("amod", "det", "compound", "poss", "nummod"):
                M[i, j] += 0.50
            # Adverb/adjective attends to a preceding modifier of the same head
            if w.dep_ in ("advmod", "amod") and wj.dep_ in ("advmod", "amod") \
                    and wj.head.i == w.head.i and sj < si:
                M[i, j] += 0.25

    # Special case: attention-sink dominance on the first token.
    # In the observed head, most later tokens send ~0.7 of their mass to
    # the first token, with the remainder spread over the original
    # local/syntactic pattern. Only the sink column is adjusted here.
    SINK_SHARE = 0.7
    ratio = SINK_SHARE / (1.0 - SINK_SHARE)
    for i in range(2, n):
        others = M[i, 1:i + 1].sum()
        if others > 0:
            M[i, 0] = ratio * others

    M = apply_causal_mask(M)
    M = make_row_stochastic(M)
    return tokens, M
