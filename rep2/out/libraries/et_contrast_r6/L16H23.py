def predict_attention_map(sentence: str, tokenizer):
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    if n == 0:
        return tokens, np.zeros((0, 0))

    # Linguistic features per model token (via spaCy alignment)
    doc = spacy_parse(sentence)
    aligned = align_tokens_to_spacy(sentence, tokens, tokenizer)
    pos = []
    for sids in aligned:
        pos.append(doc[sids[0]].pos_ if sids else "X")

    clean = [t.lstrip("\u2581") for t in tokens]
    is_punct = [(c != "" and not c[0].isalnum()) for c in clean]
    is_short_caps = [len(c) <= 2 and c.isupper() for c in clean]
    is_content = [p in ("NOUN", "PROPN") for p in pos]

    M = np.zeros((n, n))
    M[0, 0] = 1.0  # first token can only attend to itself

    for i in range(1, n):
        w = np.zeros(i + 1)  # non-BOS evidence for each source position

        for j in range(1, i + 1):
            d = i - j
            score = 0.0
            # Diffuse, recency-decaying background
            score += 0.02 * np.exp(-d / 8.0)
            # Previous-token attention
            if d == 1:
                score += 0.08
            # Induction-style copying: if the previous token occurred earlier,
            # attend to the token that followed that earlier occurrence
            if j < i and clean[i - 1] and j - 1 >= 1 and clean[j - 1] == clean[i - 1]:
                score += 0.12
            # Recent content words hold the current clause's entity
            if is_content[j] and d <= 4:
                score += 0.08 * np.exp(-max(d - 1, 0) / 1.5)
            # Repeated surface form
            if j < i and clean[j] and clean[j] == clean[i]:
                score += 0.10
            # Semantic relatives via embedding similarity (content-involved pairs only)
            if j < i and (is_content[j] or is_content[i]):
                sim = embedding_similarity(tokens, i, j, tokenizer)
                score += 0.03 * max(0.0, sim)
            # Punctuation attends to earlier punctuation
            if j < i and is_punct[i] and is_punct[j]:
                score += 0.08
            # Short capitalized labels attend to earlier short labels
            if j < i and is_short_caps[i] and is_short_caps[j]:
                score += 0.06
            w[j] = score

        row = np.zeros(i + 1)
        total = w[1:].sum()
        # The sink on BOS takes what the non-BOS evidence leaves over:
        # strong evidence lowers it, weak evidence leaves it dominant
        tail = min(0.4, 0.1 + total)
        row[0] = 1.0 - tail
        if total > 0:
            row[1:] = tail * w[1:] / total
        else:
            row[0] = 1.0
        M[i, : i + 1] = row

    return tokens, make_row_stochastic(apply_causal_mask(M))
