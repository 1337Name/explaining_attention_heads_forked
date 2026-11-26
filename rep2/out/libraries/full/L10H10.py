def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    from collections import Counter

    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    M = np.zeros((n, n), dtype=np.float64)
    if n == 0:
        return tokens, M

    doc = spacy_parse(sentence)
    s2t = align_spacy_to_tokens(sentence, tokens, tokenizer)
    t2s = align_tokens_to_spacy(sentence, tokens, tokenizer)

    # Protagonist: most frequent noun lemma (ties -> earliest occurrence)
    nouns = [w.lemma_.lower() for w in doc if w.pos_ in ("NOUN", "PROPN")]
    prot_lemma = None
    if nouns:
        counts = Counter(nouns)
        best = max(counts.values())
        prot_lemma = next(l for l in nouns if counts[l] == best)

    # Model-token index of the first mention of the protagonist noun
    prot_idx = None
    if prot_lemma is not None:
        for si, w in enumerate(doc):
            if w.pos_ in ("NOUN", "PROPN") and w.lemma_.lower() == prot_lemma:
                tis = s2t[si]
                if tis:
                    prot_idx = tis[0]
                    break

    # Per model token: does it refer to the protagonist?
    is_ref = np.zeros(n, dtype=bool)
    for i in range(n):
        for si in t2s[i]:
            if si >= len(doc):
                continue
            w = doc[si]
            if w.pos_ in ("DET", "PRON", "ADJ", "PRON") or \
               (prot_lemma is not None and w.lemma_.lower() == prot_lemma):
                is_ref[i] = True
                break

    for i in range(n):
        # Attention-sink / first-token bias (strong for early tokens)
        sink_w = 1.0 if i < 4 else 0.3
        M[i, 0] += sink_w
        # Self-attention
        M[i, i] += 0.2
        # Previous-token weak bias
        if i > 0:
            M[i, i - 1] += 0.05
        # Attend to protagonist for referring tokens
        if prot_idx is not None and is_ref[i] and prot_idx <= i:
            M[i, prot_idx] += 1.0
        # Small uniform causal background
        M[i, : i + 1] += 0.01

    # Special case: narrative with a protagonist. The head is dominated by
    # attention to the first token, and protagonist attention is much weaker
    # than the default rule predicts. Fires only when a protagonist exists.
    if prot_idx is not None and n > 4:
        for i in range(1, n):
            # Strengthen the first-token sink for all non-initial rows
            M[i, 0] += 4.0
            # Weaken protagonist attention from referring tokens (keep 0.3 of it)
            if is_ref[i] and prot_idx <= i:
                M[i, prot_idx] -= 0.7

    M = apply_causal_mask(M)
    M = make_row_stochastic(M)
    return tokens, M
