def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    if n == 0:
        return tokens, np.zeros((0, 0))

    doc = spacy_parse(sentence)
    fwd = align_tokens_to_spacy(sentence, tokens, tokenizer)

    W = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        # Attention-sink bias toward the first token
        W[i, 0] += 0.5
        # Self attention
        W[i, i] += 0.3
        # Previous-token attention (strongest for punctuation / function words)
        if i > 0:
            W[i, i - 1] += 0.25
        # Syntactic: attend to the head word of the spaCy token covering token i
        sids = fwd[i]
        if sids:
            w = doc[sids[0]]
            if w.head.i != w.i:
                hid = w.head.i
                tgts = [j for j in range(n) if j <= i and hid in fwd[j]]
                if tgts:
                    W[i, tgts[-1]] += 0.4

        # Special case: the head is a strong sink on the first token for every
        # non-initial position, and self-attention is much weaker than the
        # default. Only tokens after the first are affected.
        if i > 0:
            W[i, 0] += 2.3    # raise sink mass to roughly 0.75-0.85 of the row
            W[i, i] -= 0.25   # damp self-attention (observed ~0.03 real)

    # Diffuse background
    W += 0.01

    W = apply_causal_mask(W)
    return tokens, make_row_stochastic(W)
