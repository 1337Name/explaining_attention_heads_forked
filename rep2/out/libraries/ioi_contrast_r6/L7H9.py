def predict_attention_map(sentence: str, tokenizer):
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    doc = spacy_parse(sentence)
    al = align_tokens_to_spacy(sentence, tokens, tokenizer)

    # Per-token features from surface shape and spaCy
    keys, pos, is_name, is_punct, is_comma, is_pred, is_to = [], [], [], [], [], [], []
    for i, t in enumerate(tokens):
        clean = t.lstrip("\u0120").strip()
        keys.append(clean.lower())
        pos_tags = [doc[k].pos_ for k in al[i] if k < len(doc)]
        pos.append(pos_tags[0] if pos_tags else "")
        propn = any(p == "PROPN" for p in pos_tags)
        cap = clean[:1].isupper() and clean.isalpha() and i > 0
        is_name.append(bool(propn or cap))
        is_punct.append(clean in {",", ".", ";", ":"})
        is_comma.append(clean in {",", ";"})
        is_pred.append(any(p == "VERB" for p in pos_tags))
        is_to.append(clean.lower() == "to")

    # Subject of the first clause: earliest name-like token after the first position
    first_name = next((i for i in range(1, n) if is_name[i]), None)

    # Repeated subject: last name-like token repeating an earlier name
    s2 = None
    for i in range(n):
        if is_name[i] and any(is_name[j] and keys[j] == keys[i] for j in range(i)):
            s2 = i

    M = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        # Sink on the first token: strong in the first clause, slightly lower
        # in the copy zone after the repeated subject, lowest on the final token.
        sink_w = 0.45
        if s2 is not None and i > s2:
            sink_w = 0.1 if i == n - 1 else 0.5
        M[i, 0] += sink_w

        # Diffuse baseline over visible tokens
        M[i, : i + 1] += 0.1 / (i + 1)

        if i > 0:
            # Weak local bias
            M[i, i - 1] += 0.03
            # Coordinating conjunction directly after a name reads that name (weaker)
            if is_name[i - 1] and pos[i] == "CCONJ":
                M[i, i - 1] += 0.2
            # Token starting a new segment after boundary punctuation reads that punctuation
            if is_punct[i - 1]:
                M[i, i - 1] += 0.2

        # Commas read the first-clause subject; sentence-final periods do not
        if is_comma[i] and first_name is not None and first_name < i:
            M[i, first_name] += 0.30
        if is_punct[i]:
            for j in range(i):
                if is_punct[j]:
                    M[i, j] += 0.10

        # Copy zone after the repeated subject
        if s2 is not None and i > s2:
            if i == n - 1:
                # Final prediction token reads the repeated subject, a bit less than before
                M[i, s2] += 0.45
            elif i == s2 + 1:
                # The token right after the repeated subject splits between the
                # subject and the boundary punctuation that introduced it, if any
                if s2 - 1 >= 0 and is_punct[s2 - 1]:
                    M[i, s2 - 1] += 0.12
                    M[i, s2] += 0.22
                else:
                    M[i, s2] += 0.30
            elif is_pred[i] or is_to[i]:
                M[i, s2] += 0.18
            for j in range(s2 + 1, i):
                if is_punct[j]:
                    M[i, j] += 0.02

    M = apply_causal_mask(M)
    M = make_row_stochastic(M)
    return tokens, M
