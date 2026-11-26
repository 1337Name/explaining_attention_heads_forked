def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    if n == 0:
        return tokens, np.zeros((0, 0))

    # Identify the story's main entity: the most frequent non-stopword noun lemma.
    doc = spacy_parse(sentence)
    sp2tok = align_spacy_to_tokens(sentence, tokens, tokenizer)
    counts = {}
    for w in doc:
        if w.pos_ in ("NOUN", "PROPN") and not w.is_stop:
            key = w.lemma_.lower()
            counts[key] = counts.get(key, 0) + 1

    entity_idx = set()
    if counts:
        best = max(counts, key=counts.get)
        for k, w in enumerate(doc):
            if w.pos_ in ("NOUN", "PROPN") and w.lemma_.lower() == best:
                if k < len(sp2tok):
                    entity_idx.update(sp2tok[k])

    # Special-case detector: a protagonist that is mentioned repeatedly.
    # In this regime the head is dominated by a first-token sink and does
    # not strongly track earlier entity mentions.
    sink_mode = bool(counts) and max(counts.values()) >= 2 and len(entity_idx) > 0

    clean = [t.lstrip("\u0120").lower() for t in tokens]

    M = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        # Small uniform background over the causal prefix
        M[i, : i + 1] += 0.01

        # Attention-sink on the first token
        if sink_mode:
            M[i, 0] += 4.0 if i >= 1 else 2.0
        else:
            M[i, 0] += 2.0 if i < 4 else 0.3

        for j in range(i + 1):
            # Main entity: attend back to earlier mentions of the protagonist
            if j in entity_idx and j < i:
                M[i, j] += 0.15 if sink_mode else 1.0
            # Repetition of the same surface token
            if j < i and clean[j] == clean[i]:
                M[i, j] += 0.3
            # Local previous-token bias
            if j == i - 1:
                M[i, j] += 0.15
            # Self attention
            if j == i:
                M[i, j] += 0.1

    M = apply_causal_mask(M)
    M = make_row_stochastic(M)
    return tokens, M
