def predict_attention_map(sentence: str, tokenizer):
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    if n == 0:
        return tokens, np.zeros((0, 0))

    # Map model tokens to spaCy POS tags
    doc = spacy_parse(sentence)
    align = align_tokens_to_spacy(sentence, tokens, tokenizer)
    is_noun = np.zeros(n, dtype=bool)
    for ti, sids in enumerate(align):
        for si in sids:
            if si < len(doc) and doc[si].pos_ in ("NOUN", "PROPN"):
                is_noun[ti] = True

    # Distinct noun positions (by first occurrence of each noun lemma), in order
    noun_positions = []
    seen = set()
    for i in range(n):
        if is_noun[i]:
            key = tokens[i].lstrip("\u2581").lower()
            if key not in seen:
                seen.add(key)
                noun_positions.append(i)
    # Retrieval target: second entity noun in the sentence, else first noun
    if len(noun_positions) >= 2:
        target = noun_positions[1]
    elif len(noun_positions) == 1:
        target = noun_positions[0]
    else:
        target = None

    M = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        # Dominant attention sink on BOS
        M[i, 0] += 0.80
        # Small local component on the previous token
        if i >= 1:
            M[i, i - 1] += 0.05
        # Self-attention residue
        M[i, i] += 0.02

    # Final query position: retrieve the target noun
    if target is not None and n >= 2:
        last = n - 1
        M[last, :] = 0.0
        M[last, 0] = 0.25
        M[last, target] += 0.60
        M[last, last] += 0.05
        M[last, last - 1] += 0.05

    M = apply_causal_mask(M)
    M = make_row_stochastic(M)
    return tokens, M
