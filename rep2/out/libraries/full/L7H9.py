def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    if n == 0:
        return tokens, np.zeros((0, 0))

    # Linguistic features via spaCy alignment
    try:
        aligned = align_tokens_to_spacy(sentence, tokens, tokenizer)
        doc = spacy_parse(sentence)
        pos = []
        for sids in aligned:
            pos.append(doc[sids[0]].pos_ if sids else "X")
    except Exception:
        pos = ["X"] * n

    words = [t.lstrip("\u0120").strip() for t in tokens]
    is_punct = [w in {".", ",", "!", "?", ";", ":"} for w in words]
    is_noun = [p in ("NOUN", "PROPN") for p in pos]
    is_verbish = [p in ("VERB", "AUX", "PRON") for p in pos]

    S = np.zeros((n, n), dtype=np.float64)

    last_punct = -1
    last_noun = -1
    for i in range(n):
        # Attention sink on the first token (dominant pattern in examples)
        if i > 0:
            S[i, 0] += 0.45

        # Self attention
        S[i, i] += 0.15

        # Previous-token attention
        if i - 1 >= 0:
            S[i, i - 1] += 0.2

        # Attend to most recent sentence/clause boundary (punctuation)
        if last_punct >= 0 and last_punct != i:
            S[i, last_punct] += 0.12

        # Sentence-initial or clause-initial tokens attend to the boundary
        if i > 0 and i - 1 >= 0 and is_punct[i - 1]:
            S[i, i - 1] += 0.1

        # Verbs/pronouns attend to the most recent noun (subject-like)
        if last_noun >= 0 and is_verbish[i]:
            S[i, last_noun] += 0.12

        # Mild attention to earlier lexically/embedding-similar tokens
        for j in range(max(0, i - 40), i):
            if j in (0, i - 1, i):
                continue
            if words[j] == words[i] and words[i]:
                S[i, j] += 0.08
            elif len(words[i]) > 2 and len(words[j]) > 2:
                sim = embedding_similarity(tokens, i, j, tokenizer)
                if sim > 0.5:
                    S[i, j] += 0.03 * sim

        # Update running state
        if is_punct[i]:
            last_punct = i
        if is_noun[i]:
            last_noun = i

    # Special case: strong first-token sink regime.
    # Real attention sends most mass to token 0 and little to local/lexical
    # edges, so boost the sink and damp the non-sink components for each
    # query row. Rows with i == 0 only have self-attention and are unchanged.
    SINK_BOOST = 0.5
    NON_SINK_SCALE = 0.5
    for i in range(1, n):
        S[i, 1:i + 1] *= NON_SINK_SCALE
        S[i, 0] += SINK_BOOST

    S = apply_causal_mask(S)
    M = make_row_stochastic(S)
    return tokens, M
