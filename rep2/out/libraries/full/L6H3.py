def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    if n == 0:
        return tokens, np.zeros((0, 0))

    # Syntactic head mapping: for each model token, the model token covering
    # the spaCy head of the word it belongs to.
    doc = spacy_parse(sentence)
    fwd = align_tokens_to_spacy(sentence, tokens, tokenizer)
    head_of = [None] * n
    for ti, sids in enumerate(fwd):
        if not sids:
            continue
        w = doc[sids[0]]
        if w.head.i == w.i:
            continue  # root: no syntactic head
        # first model token covering the head word
        for tj, hs in enumerate(fwd):
            if w.head.i in hs:
                if tj <= ti:
                    head_of[ti] = tj
                break

    # Function/conjunction-like tokens get extra pull toward earlier
    # clause-level tokens (verbs, conjunctions, punctuation).
    clause_markers = {"Ġand", "Ġbut", "Ġthen", "Ġso", ".", ",", "!"}
    verb_like = set()
    for ti, sids in enumerate(fwd):
        if sids and doc[sids[0]].pos_ in ("VERB", "AUX"):
            verb_like.add(ti)

    m = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        # Attention sink on the first token
        m[i, 0] += 0.30
        # Self-attention
        m[i, i] += 0.25
        # Previous-token attention
        if i > 0:
            m[i, i - 1] += 0.15
        # Syntactic head attention
        h = head_of[i]
        if h is not None and h <= i:
            m[i, h] += 0.20
        # Clause-marker / verb pull toward most recent such token
        if tokens[i] in clause_markers or i in verb_like:
            prev = [j for j in range(i) if tokens[j] in clause_markers or j in verb_like]
            if prev:
                m[i, prev[-1]] += 0.10
        # Small diffuse component over the causal prefix
        m[i, : i + 1] += 0.05 / (i + 1)

    # Special-case handler: ordinary content tokens (not clause markers,
    # not verbs) send most of their attention to the first-token sink and
    # almost none to themselves. Other rows are left unchanged.
    for i in range(1, n):
        if tokens[i] in clause_markers or i in verb_like:
            continue
        m[i, i] *= 0.1      # suppress self-attention
        m[i, 0] += 0.60     # strengthen first-token sink

    m = apply_causal_mask(m)
    m = make_row_stochastic(m)
    return tokens, m
