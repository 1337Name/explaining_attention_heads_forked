def predict_attention_map(sentence: str, tokenizer):
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    clean = [t.lstrip("\u0120") for t in tokens]

    # Part-of-speech per model token (first aligned spaCy token), with a shape fallback.
    doc = spacy_parse(sentence)
    align = align_tokens_to_spacy(sentence, tokens, tokenizer)
    pos = []
    for i in range(n):
        tags = [doc[k].pos_ for k in align[i] if k < len(doc)]
        pos.append(tags[0] if tags else "X")

    is_name = [
        i > 0 and (pos[i] == "PROPN" or (clean[i][:1].isupper() and clean[i].isalpha()))
        for i in range(n)
    ]
    is_punct = [i > 0 and (pos[i] == "PUNCT" or clean[i] in {",", "."}) for i in range(n)]

    M = np.zeros((n, n), dtype=np.float64)
    M[0, 0] = 1.0

    for i in range(1, n):
        if is_name[i] or is_punct[i]:
            # Strong sink on the first token: name/punctuation positions are
            # dominated by the first token, with only a small residual.
            sink = 0.95
            M[i, 0] += sink
            rem = 1.0 - sink

            # Residual mass is shared among earlier name-like tokens (recency-weighted),
            # which are weak secondary targets, plus the current and previous token.
            prev_names = [j for j in range(1, i) if is_name[j]]
            if prev_names:
                w = np.array([1.0 / (i - j) for j in prev_names])
                w = w / w.sum()
                name_share = rem * 0.5
                for j, wj in zip(prev_names, w):
                    M[i, j] += name_share * wj
                rem -= name_share

            M[i, i] += rem * 0.5
            M[i, i - 1] += rem * 0.5
        else:
            M[i, 0] += 0.97
            M[i, i - 1] += 0.03

    M = apply_causal_mask(M)
    return tokens, make_row_stochastic(M)
