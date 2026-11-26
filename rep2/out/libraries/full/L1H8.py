def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    M = np.zeros((n, n), dtype=np.float64)

    def is_punct(tok):
        core = tok.replace("\u0120", "").replace("\u010a", "")
        return len(core) > 0 and all(c in '.,!?;:"\'' for c in core)

    punct_flags = [is_punct(t) for t in tokens]

    # Special case: the first punctuation mark in the sentence acts as a
    # global clause anchor that later tokens weakly attend to.
    first_punct = next((k for k, f in enumerate(punct_flags) if f), -1)

    last_punct = -1
    for i in range(n):
        # Attention sink on the first token (strongest near the start)
        M[i, 0] += 1.0 if i < 5 else 0.4
        # Self attention. Special case: content words show much weaker
        # self-attention than punctuation/sentence-initial tokens.
        if punct_flags[i] or i == 0:
            M[i, i] += 0.5
        else:
            M[i, i] += 0.15
        # Previous-token attention
        if i >= 1:
            M[i, i - 1] += 0.3
        # Most recent punctuation (sentence/clause boundary attention)
        if last_punct >= 0 and last_punct < i:
            M[i, last_punct] += 0.4
        # Special case: weak attention to the sentence's first clause anchor
        # when it is not already the most recent punctuation.
        if first_punct >= 0 and first_punct < i and first_punct != last_punct:
            M[i, first_punct] += 0.15
        # Repeated-token attention (weak)
        for j in range(i):
            if tokens[j] == tokens[i]:
                M[i, j] += 0.2
        # Small uniform floor over the causal context
        M[i, : i + 1] += 0.01
        if punct_flags[i]:
            last_punct = i

    M = apply_causal_mask(M)
    M = make_row_stochastic(M)
    return tokens, M
