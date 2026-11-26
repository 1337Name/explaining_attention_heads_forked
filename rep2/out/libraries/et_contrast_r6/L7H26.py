def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    clean = [t.lstrip("\u2581") for t in tokens]

    # Part-of-speech per model token via spaCy alignment
    doc = spacy_parse(sentence)
    aligned = align_tokens_to_spacy(sentence, tokens, tokenizer)
    pos = []
    for sids in aligned:
        tags = {doc[s].pos_ for s in sids if s < len(doc)}
        pos.append(tags)

    def salient(i):
        # content-like tokens: alphabetic, and either a noun/proper noun
        # or a capitalized (non-initial) word
        w = clean[i]
        if not w or not any(c.isalpha() for c in w):
            return False
        if "PROPN" in pos[i] or "NOUN" in pos[i]:
            return True
        return i > 0 and w[0].isupper()

    SINK_W = 5.0     # baseline weight on the first token
    SAME_W = 0.15    # weight on earlier occurrences of a salient token
    INDUCT_W = 0.35  # weight on the token that followed an earlier occurrence

    raw = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        raw[i, 0] += SINK_W
        if not salient(i):
            continue
        key = clean[i].lower()
        matches = [k for k in range(i)
                   if clean[k] and clean[k].lower() == key and salient(k)]
        if not matches:
            continue
        m = len(matches)
        for k in matches:
            # attend to the earlier occurrence, shared across matches
            raw[i, k] += SAME_W / m
            # induction: attend to what followed the earlier occurrence
            if k + 1 <= i:
                raw[i, k + 1] += INDUCT_W / m

    raw = apply_causal_mask(raw)
    for i in range(n):
        raw[i, i] += 0.02
    mat = make_row_stochastic(apply_causal_mask(raw))
    return tokens, mat
