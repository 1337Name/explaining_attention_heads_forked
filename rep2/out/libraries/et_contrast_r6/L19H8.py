def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    if n == 0:
        return tokens, np.zeros((0, 0))

    # Part-of-speech per model token, via spaCy alignment
    doc = spacy_parse(sentence)
    align = align_tokens_to_spacy(sentence, tokens, tokenizer)
    pos = []
    for sids in align:
        if sids:
            pos.append(doc[sids[0]].pos_)
        else:
            pos.append("X")

    is_content = [p in ("NOUN", "PROPN") for p in pos]

    M = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        if i == 0:
            M[i, 0] = 1.0
            continue

        # Dominant attention sink on the first token
        sink = 0.90
        if tokens[i] in ("<s>", "</s>"):
            sink = 0.95
        M[i, 0] = sink
        remaining = 1.0 - sink

        # Secondary weights: earlier content nouns and repeated/similar tokens,
        # with recency decay
        w = np.zeros(i + 1)
        for j in range(1, i):
            score = 0.0
            if is_content[j]:
                score += 1.0
            if tokens[j] == tokens[i]:
                score += 1.0
            else:
                sim = embedding_similarity(tokens, i, j, tokenizer)
                score += max(0.0, sim)
            if score > 0:
                decay = np.exp(-(i - j) / 40.0)
                w[j] = score * decay

        total = w.sum()
        if total > 0:
            M[i, : i + 1] += remaining * w / total
        else:
            M[i, 0] += remaining

    M = apply_causal_mask(M)
    M = make_row_stochastic(M)
    return tokens, M
