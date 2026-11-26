def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    if n == 0:
        return tokens, np.zeros((0, 0))

    # Syntactic head mapping: model token -> model token index of spaCy head
    doc = spacy_parse(sentence)
    fwd = align_tokens_to_spacy(sentence, tokens, tokenizer)
    spacy_to_tok = {}
    for ti, sids in enumerate(fwd):
        for si in sids:
            spacy_to_tok.setdefault(si, []).append(ti)

    M = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        # Uniform causal baseline
        M[i, : i + 1] += 0.05 / (i + 1)

        # Attention sink on first token
        M[i, 0] += 0.45

        # Self attention
        M[i, i] += 0.12

        # Previous-token attention
        if i >= 1:
            M[i, i - 1] += 0.18

        # Second-token ("upon") pull
        if i >= 1:
            M[i, 1] += 0.08

        # Syntactic head attention (weaker)
        if i < len(fwd) and fwd[i]:
            k = fwd[i][0]
            h = doc[k].head.i
            if h != k and h in range(len(doc)):
                cands = [j for j in spacy_to_tok.get(h, []) if j < i]
                if cands:
                    M[i, cands[-1]] += 0.12

        # --- Added special case 1: sink strengthens with position ---
        # Later tokens attend to the first token much more strongly than
        # the original constant sink predicts; early tokens are unchanged.
        if i > 8:
            M[i, 0] += 0.30 * min(1.0, (i - 8) / 16.0)

        # --- Added special case 2: commas pull toward the second token ---
        # Clause-initial comma ("Once upon a time,") attends to "upon".
        if i >= 2:
            t = tokens[i].replace("\u0120", "").strip()
            if t == ",":
                M[i, 1] += 0.25

    M = apply_causal_mask(M)
    return tokens, make_row_stochastic(M)
