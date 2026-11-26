def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    if n == 0:
        return tokens, np.zeros((0, 0), dtype=np.float64)

    m = np.zeros((n, n), dtype=np.float64)
    # First token: attends to itself
    m[0, 0] = 1.0

    # Special-case detection: does spaCy mark this model token as the start
    # of a sentence (or of a clause following sentence-internal punctuation)?
    # Evaluation shows the first-token "sink" edge is never real for these
    # positions, so the sink term is suppressed for them.
    try:
        doc = _get_nlp()(sentence)
        align = align_tokens_to_spacy(sentence, tokens, tokenizer)
        boundary = np.zeros(n, dtype=bool)
        for i, sids in enumerate(align):
            for si in sids:
                if doc[si].is_sent_start or (si > 0 and doc[si - 1].text in {".", "!", "?", ","}):
                    boundary[i] = True
    except Exception:
        boundary = np.zeros(n, dtype=bool)

    for i in range(1, n):
        if boundary[i]:
            # Boundary tokens: purely previous-token attention
            m[i, i - 1] += 1.0
        else:
            # Dominant previous-token attention
            m[i, i - 1] += 0.9
            # Small secondary weight on the first token (sink-like behavior)
            m[i, 0] += 0.1

    m = apply_causal_mask(m)
    m = make_row_stochastic(m)
    return tokens, m
