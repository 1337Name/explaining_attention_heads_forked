def predict_attention_map(sentence: str, tokenizer):
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    if n == 0:
        return tokens, np.zeros((0, 0))

    aligned = align_tokens_to_spacy(sentence, tokens, tokenizer)
    doc = spacy_parse(sentence)

    # Coarse spaCy POS per model token ("" if unaligned)
    pos = [doc[aligned[i][0]].pos_ if aligned[i] else "" for i in range(n)]

    # Normalized surface forms for repetition detection
    norm = [t.lstrip("\u2581").lower() for t in tokens]

    # Punctuation by POS or by surface shape
    is_punct = [
        pos[i] == "PUNCT" or (norm[i] != "" and not any(c.isalnum() for c in norm[i]))
        for i in range(n)
    ]

    FUNCTION_POS = {"ADP", "PART", "AUX", "CCONJ", "SCONJ", "PRON"}

    # Clause period: repeated clauses separated by commas/semicolons
    sep_idx = [k for k, t in enumerate(norm) if t in {",", ";"}]
    period = None
    if len(sep_idx) >= 2:
        med = float(np.median(np.diff(sep_idx)))
        if med > 1:
            period = int(round(med))

    M = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        row = np.zeros(n, dtype=np.float64)

        # Small self-attention; first token has only itself
        row[i] += 0.02
        if i == 0:
            M[i] = row
            continue

        is_det = pos[i] == "DET"

        # 1) Attention sink on the first token, by token role
        if is_det:
            sink = 0.12
        elif is_punct[i]:
            sink = 0.65
        elif pos[i] in FUNCTION_POS:
            sink = 0.40
        else:
            sink = 0.60
        row[0] += sink

        # 2) Previous-token attention (small)
        row[i - 1] += 0.04

        # 3) Clause-periodic attention: aligned position in the previous clause.
        #    Determiners look at the material that follows their counterpart
        #    (the noun and the words after it); other tokens look weakly at
        #    their counterpart and its successor.
        if period is not None:
            a = i - period
            if is_det:
                offs = {1: 0.50, 2: 0.15, 3: 0.10}
            else:
                offs = {0: 0.10, 1: 0.12}
            for d, w in offs.items():
                j = a + d
                if 1 <= j < i:
                    row[j] += w

        # 4) Content matching for the remaining budget
        scores = np.zeros(i, dtype=np.float64)
        for j in range(1, i):
            if is_det:
                # Determiners attend to earlier content, not to other determiners/punctuation
                if pos[j] != "DET" and not is_punct[j]:
                    scores[j] = 1.0
            else:
                s = 0.0
                if pos[j] and pos[j] == pos[i]:
                    s += 1.0
                if norm[j] and norm[j] == norm[i]:
                    s += 1.0
                if i >= 2:
                    sim = embedding_similarity(tokens, i, j, tokenizer)
                    if sim > 0.5:
                        s += sim
                scores[j] = s

        budget = max(0.0, 1.0 - row.sum())
        tot = scores.sum()
        if tot > 0:
            row[:i] += 0.85 * budget * scores / tot
            row[0] += 0.15 * budget
        else:
            row[0] += budget

        M[i] = row

    M = apply_causal_mask(M)
    M = make_row_stochastic(M)
    return tokens, M
