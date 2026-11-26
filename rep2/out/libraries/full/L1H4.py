def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    if n == 0:
        return tokens, np.zeros((0, 0))

    # Coarse POS per model token via spaCy alignment
    try:
        doc = _get_nlp()(sentence)
        fwd = align_tokens_to_spacy(sentence, tokens, tokenizer)
        pos = []
        for sids in fwd:
            tags = [doc[k].pos_ for k in sids if k < len(doc)]
            pos.append(tags[0] if tags else "X")
        lemmas = []
        for sids in fwd:
            lem = [doc[k].lemma_.lower() for k in sids if k < len(doc)]
            lemmas.append(lem[0] if lem else tokens[len(lemmas)].lstrip("\u0120").lower())
    except Exception:
        pos = ["X"] * n
        lemmas = [t.lstrip("\u0120").lower() for t in tokens]

    content_pos = {"NOUN", "PROPN", "VERB", "ADJ", "ADV"}
    is_content = [p in content_pos for p in pos]

    M = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        row = np.full(i + 1, 0.02)
        # Attention sink on first token
        row[0] += 0.6
        # Previous-token pull
        if i - 1 >= 0:
            row[i - 1] += 0.8
        # Self-attention, strong for content words
        row[i] += 2.0 if is_content[i] else 0.5
        # Same-word / same-lemma earlier occurrences
        for j in range(i):
            if lemmas[j] == lemmas[i] and is_content[i]:
                row[j] += 1.5
            elif tokens[j] == tokens[i] and tokens[i] not in ("\u0120the", "\u0120a"):
                row[j] += 0.5
        # Content words gently attend to earlier content words (head-like)
        if is_content[i]:
            for j in range(i - 1, -1, -1):
                if is_content[j]:
                    row[j] += 0.15
                    break
        M[i, : i + 1] = row

    M = apply_causal_mask(M)
    M = make_row_stochastic(M)
    return tokens, M
