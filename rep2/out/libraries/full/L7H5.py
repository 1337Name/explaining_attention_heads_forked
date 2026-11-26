def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    if n == 0:
        return tokens, np.zeros((0, 0))

    doc = spacy_parse(sentence)
    fwd = align_tokens_to_spacy(sentence, tokens, tokenizer)

    # Map each spaCy token to the last model token covering it (for head lookup)
    spacy_to_tok = {}
    for ti, sids in enumerate(fwd):
        for si in sids:
            spacy_to_tok.setdefault(si, []).append(ti)

    # Syntactic head index (in model-token space) for each model token
    head_tok = [None] * n
    for ti, sids in enumerate(fwd):
        if not sids:
            continue
        k = sids[0]
        if k >= len(doc):
            continue
        h = doc[k].head.i
        if h == k or h not in spacy_to_tok:
            continue
        cands = [t for t in spacy_to_tok[h] if t <= ti]
        if cands:
            head_tok[ti] = cands[0]

    content_pos = {"NOUN", "VERB", "PROPN", "ADJ"}
    is_content = np.zeros(n)
    for ti, sids in enumerate(fwd):
        for si in sids:
            if si < len(doc) and doc[si].pos_ in content_pos:
                is_content[ti] = 1.0
                break

    M = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        # First-token sink
        M[i, 0] += 0.3
        # Self-attention
        M[i, i] += 0.3
        # Previous-token bias
        if i > 0:
            M[i, i - 1] += 0.1
        # Syntactic head attention
        h = head_tok[i]
        if h is not None and h <= i:
            M[i, h] += 0.3
        # Recency-weighted attention to earlier content words
        for j in range(i + 1):
            if is_content[j]:
                M[i, j] += 0.05 * np.exp(-(i - j) / 20.0)

    # --- Special case: narrative sink pattern ---
    # Long sentences opening with a function-like word (e.g. "Once ...") show
    # heavy attention to token 0 and very little self-attention in the head.
    sink_openers = {"ADV", "SCONJ", "ADP", "DET", "PRON", "INTJ"}
    if n >= 8 and len(doc) > 0 and doc[0].pos_ in sink_openers:
        for i in range(1, n):
            M[i, 0] += 1.5                         # strengthen first-token sink
            M[i, i] = max(M[i, i] - 0.25, 0.0)     # weaken self-attention (0.3 -> ~0.05)

    M = apply_causal_mask(M)
    M = make_row_stochastic(M)
    return tokens, M
