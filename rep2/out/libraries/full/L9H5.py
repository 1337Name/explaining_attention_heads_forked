def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    if n == 0:
        return tokens, np.zeros((0, 0))

    # Linguistic features via spaCy alignment
    doc = _get_nlp()(sentence)
    fwd = align_tokens_to_spacy(sentence, tokens, tokenizer)
    pos = []
    for sids in fwd:
        pos.append(doc[sids[0]].pos_ if sids else "")

    is_noun = np.array([1.0 if p in ("NOUN", "PROPN") else 0.0 for p in pos])
    is_punct = np.array([
        1.0 if t.lstrip("\u0120").strip() in (".", ",", "!", "?", '"', "'", "!\"", "\u010a")
        or t.lstrip("\u0120") in ('"', "!\"", '."', ',"') else 0.0
        for t in tokens
    ])

    M = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(i + 1):
            score = 0.01  # diffuse background
            # First-token sink (strongest in the examples for early tokens)
            if j == 0:
                score += 0.25
            # Self-attention
            if j == i:
                score += 0.30
            # Previous-token recency
            if j == i - 1:
                score += 0.05
            # Earlier repeats of the same token
            if j < i and tokens[j] == tokens[i]:
                score += 0.50
            # Semantic relatives in embedding space
            if j < i and tokens[j] != tokens[i]:
                sim = embedding_similarity(tokens, i, j, tokenizer)
                if sim > 0.4:
                    score += 0.10 * sim
            # Content nouns earlier in the text get attention, with mild recency decay
            if j < i and is_noun[j] > 0:
                score += 0.15 * np.exp(-(i - j) / 25.0)
            # Punctuation keys get a small boost
            if is_punct[j] > 0:
                score += 0.04
            M[i, j] = score

    M = apply_causal_mask(M)
    M = make_row_stochastic(M)

    # --- Special-case handler: first-token sink for longer narrative inputs ---
    # In longer sentences the real head routes most of each row's mass to
    # token 0 ("Once"), while the original scores spread it over self/repeat
    # edges. Fire only for longer inputs; otherwise keep the original behavior.
    SINK_MIN_LEN = 10
    SINK_MASS = 0.85
    if n >= SINK_MIN_LEN:
        for i in range(1, n):
            rest = M[i, 1:i + 1].copy()   # original relative weights for j >= 1
            s = rest.sum()
            new_row = np.zeros(i + 1)
            new_row[0] = SINK_MASS
            if s > 0:
                new_row[1:] = (1.0 - SINK_MASS) * rest / s
            else:
                new_row[0] = 1.0
            M[i, :i + 1] = new_row

    return tokens, make_row_stochastic(apply_causal_mask(M))
