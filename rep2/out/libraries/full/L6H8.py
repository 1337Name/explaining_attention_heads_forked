def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    M = np.zeros((n, n), dtype=np.float64)

    # Positional components
    for i in range(n):
        M[i, i] += 0.20                      # self-attention
        if i > 0:
            M[i, i - 1] += 0.30              # previous-token pattern
        M[i, 0] += 0.20                      # first-token sink
        M[i, : i + 1] += 0.30 / (i + 1)      # diffuse causal background

    # Syntactic components via spaCy alignment
    try:
        doc = spacy_parse(sentence)
        fwd = align_tokens_to_spacy(sentence, tokens, tokenizer)

        # spaCy token index -> representative model token index (first covering token)
        sp2tok = {}
        for ti, sids in enumerate(fwd):
            for si in sids:
                sp2tok.setdefault(si, ti)

        for i in range(n):
            if not fwd[i]:
                continue
            w = doc[fwd[i][0]]
            # Modifier -> head edge (head must be causally visible)
            if w.dep_ in ("amod", "advmod", "det", "compound", "nummod") and w.head.i != w.i:
                j = sp2tok.get(w.head.i)
                if j is not None and j <= i and j != i:
                    M[i, j] += 0.35
            # Head -> modifier edge (modifier must come before the head)
            for c in w.children:
                if c.dep_ in ("amod", "advmod", "det", "compound") and c.i < w.i:
                    j = sp2tok.get(c.i)
                    if j is not None and j <= i and j != i:
                        M[i, j] += 0.20
    except Exception:
        pass

    # Long-context attention-sink handler: in longer passages the head routes
    # most of each row's mass to the first token, with the strength growing
    # with length. Short inputs are left exactly as the original computes them.
    if n >= 16:
        sink_boost = min(2.0, 0.08 * n)
        for i in range(1, n):
            M[i, 0] += sink_boost

    M = apply_causal_mask(M)
    M = make_row_stochastic(M)
    return tokens, M
