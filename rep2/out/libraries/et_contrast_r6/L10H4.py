def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    M = np.zeros((n, n), dtype=np.float64)
    if n == 0:
        return tokens, M

    def clean(t):
        return t.replace("\u2581", "").strip()

    texts = [clean(t) for t in tokens]

    # Per-token linguistic features via spaCy (first overlapping spaCy token)
    doc = spacy_parse(sentence)
    align = align_tokens_to_spacy(sentence, tokens, tokenizer)
    pos, lem = [], []
    for k in range(n):
        idxs = [x for x in align[k] if x < len(doc)]
        if idxs:
            w = doc[idxs[0]]
            pos.append(w.pos_)
            lem.append(w.lemma_.lower() if w.lemma_ else texts[k].lower())
        else:
            pos.append("X")
            lem.append(texts[k].lower())

    # Function-like / predicate tokens have a weaker sink; nominal and
    # punctuation tokens have a stronger one.
    FUNCTION_LIKE = {"AUX", "VERB", "ADP", "CCONJ", "SCONJ", "PART", "PRON"}

    for i in range(n):
        row = np.zeros(i + 1, dtype=np.float64)
        if i == 0:
            row[0] = 1.0
            M[0, :1] = row
            continue

        # Sink strength: role-dependent, and stronger near the start of the text
        sink = 0.68 if pos[i] in FUNCTION_LIKE else 0.85
        if i < 8:
            sink = max(sink, 0.93)
        body = 1.0 - sink

        # Earlier tokens of the same lemma and POS (repetition of function/content words)
        rep = [j for j in range(1, i)
               if lem[j] == lem[i] and pos[j] == pos[i] and pos[i] != "PUNCT"]
        # Earlier punctuation (weak secondary sinks)
        punct = [j for j in range(1, i) if pos[j] == "PUNCT"]

        f_prev = 0.10 if i >= 2 else 0.0
        f_rep = 0.35 if rep else 0.0
        f_punct = 0.10 if punct else 0.0
        f_diff = 1.0 - f_prev - f_rep - f_punct

        # Local component: previous token
        if i >= 2:
            row[i - 1] += body * f_prev
        # Same-lemma repetition
        for j in rep:
            row[j] += body * f_rep / len(rep)
        # Punctuation
        for j in punct:
            row[j] += body * f_punct / len(punct)
        # Diffuse remainder over earlier non-initial tokens
        targets = list(range(1, i))
        if targets:
            row[1:i] += body * f_diff / len(targets)
        else:
            row[0] += body * f_diff

        row[0] += sink
        M[i, : i + 1] = row

    M = apply_causal_mask(M)
    M = make_row_stochastic(M)
    return tokens, M
