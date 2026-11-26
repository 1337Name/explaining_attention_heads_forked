def predict_attention_map(sentence: str, tokenizer):
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    doc = spacy_parse(sentence)
    aligned = align_tokens_to_spacy(sentence, tokens, tokenizer)

    # Per-model-token features: content noun and sentence-boundary punctuation
    is_noun = np.zeros(n)
    is_punct = np.zeros(n)
    for ti, sids in enumerate(aligned):
        for si in sids:
            if si < len(doc):
                w = doc[si]
                if w.pos_ in ("NOUN", "PROPN"):
                    is_noun[ti] = 1.0
        clean = tokens[ti].replace("\u0120", "").replace("\u010a", "")
        if clean and all(c in '.,!?;:"\'' for c in clean):
            is_punct[ti] = 1.0
    # Sentence-final period gets the strongest boundary signal
    for ti in range(n):
        if tokens[ti].replace("\u0120", "").endswith("."):
            is_punct[ti] = 1.0

    # Special-case: attention-sink pattern. Detected when the sentence opens
    # with a non-punctuation token, which is the regime where the real head
    # routes almost all mass to position 0 and barely self-attends.
    first_clean = tokens[0].replace("\u0120", "").replace("\u010a", "") if n else ""
    sink_mode = bool(first_clean) and not all(c in '.,!?;:"\'' for c in first_clean)
    SINK_BOOST = 6.0      # extra logit for the first-token sink (non-first queries)
    SELF_DAMP = 1.5       # reduction of self-attention bonus in sink mode

    logits = np.full((n, n), -np.inf)
    for i in range(n):
        for j in range(i + 1):
            s = 0.0
            if j == 0:
                s += 2.5                       # first-token sink
                if sink_mode and i > 0:
                    s += SINK_BOOST            # special case: strong sink routing
            if j == i:
                s += 2.0                       # self-attention
                if sink_mode and i > 0:
                    s -= SELF_DAMP             # special case: real head rarely self-attends
            if j == i - 1:
                s += 0.5                       # previous-token bias
            s += 1.5 * is_punct[j]             # sentence/clause boundaries
            s += 1.0 * is_noun[j]              # salient nouns / entities
            s += 1.0 * np.exp(-(i - j) / 4.0)  # local recency
            logits[i, j] = s

    # Softmax per row over causal positions
    M = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        row = logits[i, : i + 1]
        row = row - row.max()
        e = np.exp(row)
        M[i, : i + 1] = e / e.sum()

    M = apply_causal_mask(M)
    M = make_row_stochastic(M)
    return tokens, M
