def predict_attention_map(sentence: str, tokenizer):
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    M = np.zeros((n, n), dtype=np.float64)

    # Structural target: first content noun (spaCy NOUN/PROPN) after the first comma.
    doc = spacy_parse(sentence)
    a2t = align_spacy_to_tokens(sentence, tokens, tokenizer)
    target_tokens = []
    comma_pos = None
    for w in doc:
        if w.text == ",":
            comma_pos = w.i
            break
    if comma_pos is not None:
        for w in doc[comma_pos + 1:]:
            if w.pos_ in ("NOUN", "PROPN"):
                target_tokens = [t for t in a2t[w.i] if t < n]
                break

    comma_idx = [j for j, t in enumerate(tokens) if t in (",", "\u2581,")]

    for i in range(n):
        if i == 0:
            M[0, 0] = 1.0
            continue

        # Dominant sink: BOS token.
        M[i, 0] += 0.85

        # Weak local / punctuation components.
        M[i, i - 1] += 0.03
        for j in comma_idx:
            if j <= i:
                M[i, j] += 0.02

        # Weak repetition component: earlier identical tokens.
        for j in range(1, i):
            if tokens[j] == tokens[i]:
                M[i, j] += 0.02

        # Final query positions: redirect part of the sink mass to the
        # second-entity noun, as the head does at "... contains the".
        if target_tokens and i >= n - 2:
            boost = 0.35 if i == n - 1 else 0.10
            share = boost / len(target_tokens)
            for t in target_tokens:
                if t <= i:
                    M[i, t] += share
            M[i, 0] *= (1.0 - boost)

    M = apply_causal_mask(M)
    M = make_row_stochastic(M)
    return tokens, M
