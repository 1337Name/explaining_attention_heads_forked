def predict_attention_map(sentence: str, tokenizer):
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    doc = spacy_parse(sentence)
    align = align_tokens_to_spacy(sentence, tokens, tokenizer)

    pos = [doc[sids[0]].pos_ if sids else "X" for sids in align]
    is_propn = [p == "PROPN" for p in pos]
    is_punct = [p == "PUNCT" for p in pos]
    is_cconj = [p == "CCONJ" for p in pos]
    clean = [t.lstrip("\u0120").lower() for t in tokens]

    # Predicate-like material that tends to look back at the clause subject
    predicate_pos = {"VERB", "PART", "ADP", "CCONJ", "SCONJ", "ADV"}

    W = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        if i == 0:
            W[0, 0] = 1.0
            continue

        # Diffuse component: a small share spread over all preceding tokens
        W[i, : i + 1] += 0.15 / (i + 1)

        # Base sink on the first token (weaker for punctuation)
        sink = 0.45 if is_punct[i] else 0.55

        # Clause subject: nearest proper noun that opens the current clause
        # (directly preceded by punctuation), searched without crossing a boundary.
        cand = None
        if pos[i] in predicate_pos and not is_propn[i]:
            for j in range(i - 1, 0, -1):
                if is_punct[j]:
                    break
                if is_propn[j] and is_punct[j - 1]:
                    cand = j
                    break

        if cand is not None:
            # Predicate tokens split part of their mass to the clause subject,
            # with weight decaying with distance
            sink = 0.30
            dist = i - cand
            W[i, cand] += 0.18 if dist <= 3 else 0.12

        W[i, 0] += sink

        # Weak local attention to self and previous token
        W[i, i] += 0.06
        W[i - 1, ] if False else None
        W[i, i - 1] += 0.03

        # A conjunction attends back to the conjunct it joins
        if is_cconj[i]:
            W[i, i - 1] += 0.2

        # Punctuation spreads a little mass over earlier proper nouns
        if is_punct[i]:
            for j in range(1, i):
                if is_propn[j]:
                    W[i, j] += 0.08

        # A proper noun re-attends to earlier occurrences of the same name
        if is_propn[i]:
            for j in range(1, i):
                if clean[j] == clean[i]:
                    W[i, j] += 0.1

    W = apply_causal_mask(W)
    W = make_row_stochastic(W)
    return tokens, W
