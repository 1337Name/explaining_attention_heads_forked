def predict_attention_map(sentence: str, tokenizer):
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    doc = spacy_parse(sentence)
    spacy_map = align_tokens_to_spacy(sentence, tokens, tokenizer)

    def clean(t):
        return t.lstrip("\u0120").strip()

    # Name-like tokens: proper nouns / named entities (general, via spaCy),
    # restricted to alphabetic word pieces.
    name_like = []
    for i, t in enumerate(tokens):
        c = clean(t)
        is_name = False
        if c.isalpha():
            for k in spacy_map[i]:
                if k < len(doc) and (doc[k].pos_ == "PROPN" or doc[k].ent_type_):
                    is_name = True
                    break
        name_like.append(is_name)

    M = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        # Default: attend to the first token (sink)
        M[i, 0] = 1.0

        # Induction for repeated names only: find the most recent earlier
        # occurrence of the same name (skipping the first token) and attend
        # to the token that followed it.
        if i > 0 and name_like[i]:
            prev = None
            ci = clean(tokens[i]).lower()
            for j in range(i - 1, 0, -1):
                if name_like[j] and clean(tokens[j]).lower() == ci:
                    prev = j
                    break
            if prev is not None and prev + 1 <= i:
                M[i, :] = 0.0
                M[i, prev + 1] = 0.85
                M[i, 0] += 0.15

    M = apply_causal_mask(M)
    M = make_row_stochastic(M)
    return tokens, M
