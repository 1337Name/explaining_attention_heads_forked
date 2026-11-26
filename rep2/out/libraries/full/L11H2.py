def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    if n == 0:
        return tokens, np.zeros((0, 0))

    # Map model tokens to spaCy tokens for linguistic features
    doc = spacy_parse(sentence)
    fwd = align_tokens_to_spacy(sentence, tokens, tokenizer)

    # Identify content nouns and repeated topic entities
    lemma_counts = {}
    noun_like = set()
    for ti, sids in enumerate(fwd):
        for si in sids:
            w = doc[si]
            if w.pos_ in ("NOUN", "PROPN"):
                noun_like.add(ti)
                lemma_counts[w.lemma_.lower()] = lemma_counts.get(w.lemma_.lower(), 0) + 1

    topic_lemmas = {l for l, c in lemma_counts.items() if c >= 2}
    entity_idx = set()
    for ti, sids in enumerate(fwd):
        for si in sids:
            w = doc[si]
            if ti in noun_like and w.lemma_.lower() in topic_lemmas:
                entity_idx.add(ti)
    noun_only = noun_like - entity_idx

    # Punctuation / boundary tokens
    def clean(t):
        return t.replace("\u0120", "").replace("\u010a", "\n").strip()

    punct_set = {".", "!", "?", ",", "\"", "\n", "'", "!\"", ".\""}
    is_punct = [
        (clean(t) in punct_set) or (t in ("\u010a",)) or (clean(t) == "" and t != "")
        for t in tokens
    ]

    # Special case: repeated topic entities present -> the head behaves as a
    # strong first-token sink and does not attract attention to entities.
    sink_mode = len(entity_idx) > 0 and n > 4

    M = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        if sink_mode and i > 0:
            # Dominant attention sink to first token
            M[i, 0] += 0.85
            # Weak self and previous-token attention
            M[i, i] += 0.02
            M[i, i - 1] += 0.05
            for j in range(1, i):
                # Entities no longer attract attention in this mode
                if j in entity_idx:
                    M[i, j] += 0.01
                # Sentence boundaries still attend to earlier boundaries, weakly
                if is_punct[i] and is_punct[j]:
                    M[i, j] += 0.02
            continue

        # Attention sink to first token
        M[i, 0] += 0.30
        # Self attention
        M[i, i] += 0.20
        # Previous-token recency
        if i > 0:
            M[i, i - 1] += 0.05

        for j in range(i + 1):
            # Topic entities attract attention from everywhere after them
            if j in entity_idx:
                M[i, j] += 0.40
            elif j in noun_only:
                M[i, j] += 0.08
            # Repeated identical token
            if j < i and tokens[j] == tokens[i]:
                M[i, j] += 0.15
            # Punctuation attends to earlier punctuation (sentence boundaries)
            if is_punct[i] and is_punct[j] and j < i:
                M[i, j] += 0.10

    M = apply_causal_mask(M)
    M = make_row_stochastic(M)
    return tokens, M
