def predict_attention_map(sentence: str, tokenizer):
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    if n == 0:
        return tokens, np.zeros((0, 0))

    doc = spacy_parse(sentence)
    align = align_tokens_to_spacy(sentence, tokens, tokenizer)

    # Name-like tokens: spaCy proper nouns, or capitalized word tokens (not the first token)
    name = np.zeros(n, dtype=bool)
    # Clause-boundary-like tokens (verbs, prepositions, punctuation): these are the
    # positions where the head spreads mass back onto earlier names.
    boundary = np.zeros(n, dtype=bool)
    for i, sids in enumerate(align):
        valid = [s for s in sids if s < len(doc)]
        pos = [doc[s].pos_ for s in valid]
        clean = tokens[i].lstrip("\u0120").strip()
        is_propn = "PROPN" in pos
        is_cap = i > 0 and clean[:1].isupper()
        name[i] = bool(is_propn or is_cap)

        is_punct = clean == "" or not any(ch.isalnum() for ch in clean)
        is_boundary_pos = any(p in ("VERB", "ADP") for p in pos)
        boundary[i] = bool((is_punct or is_boundary_pos) and not name[i])

    M = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        if i == 0:
            M[0, 0] = 1.0
            continue

        # Attention-sink mass on the first token: near-total for most queries,
        # lower only at clause-boundary positions where earlier names are retrieved.
        sink = 0.6 if boundary[i] else 0.92
        M[i, 0] += sink

        cands = [j for j in range(1, i + 1) if name[j]]
        if not cands:
            M[i, 0] = 1.0
            continue

        scores = []
        for j in cands:
            recency = np.exp(-0.15 * (i - j))
            sim = max(0.0, embedding_similarity(tokens, i, j, tokenizer))
            scores.append(recency * (1.0 + 3.0 * sim))
        scores = np.array(scores, dtype=np.float64)
        scores /= scores.sum()
        for j, s in zip(cands, scores):
            M[i, j] += (1.0 - sink) * s

    M = apply_causal_mask(M)
    return tokens, make_row_stochastic(M)
