def predict_attention_map(sentence: str, tokenizer):
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    M = np.zeros((n, n), dtype=np.float64)

    # Coarse part-of-speech per model token (via spaCy alignment).
    try:
        doc = spacy_parse(sentence)
        align = align_tokens_to_spacy(sentence, tokens, tokenizer)
        pos = [doc[s[0]].pos_ if s else "X" for s in align]
    except Exception:
        pos = ["X"] * n

    # Base pattern: attention sink on the first token plus small local mass.
    for i in range(n):
        M[i, 0] += 0.85
        M[i, i] += 0.03
        if i > 0:
            M[i, i - 1] += 0.03

    # Induction-style copying: a relational token (function word / proper noun /
    # verb) attends to the token that followed its most recent earlier occurrence.
    # Content nouns and determiners do not use this route.
    relational = {"AUX", "ADP", "PROPN", "VERB"}
    for i in range(1, n):
        j = None
        for p in range(i - 1, -1, -1):
            if tokens[p] == tokens[i]:
                j = p
                break
        if j is not None and j + 1 <= i:
            w = 0.30 if pos[i] in relational else 0.03
            M[i, j + 1] += w

    # Retrieval: the final query asks for the contents of a box identifier.
    box_positions = [k for k, t in enumerate(tokens) if t == "\u2581Box"]
    if box_positions and box_positions[-1] + 1 < n - 1:
        b = box_positions[-1]
        ident = tokens[b + 1]
        match = None
        for j in range(b - 1, 0, -1):
            if tokens[j] == ident and tokens[j - 1] == "\u2581Box":
                match = j
                break
        if match is not None:
            k = match - 2
            while k >= 0 and tokens[k] != "\u2581is":
                k -= 1
            ent = k - 1 if k > 0 else None
            if ent is not None:
                for i in range(b + 2, n):
                    M[i, ent] += 0.30 if i == n - 1 else 0.10

    M = apply_causal_mask(M)
    M = make_row_stochastic(M)
    return tokens, M
