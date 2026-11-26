def predict_attention_map(sentence: str, tokenizer):
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    if n == 0:
        return tokens, np.zeros((0, 0))

    alignment = align_tokens_to_spacy(sentence, tokens, tokenizer)
    doc = spacy_parse(sentence)

    def norm(t):
        return t.lstrip("\u0120").strip().lower()

    def clean(t):
        return t.lstrip("\u0120").strip()

    # Proper-noun detection (spaCy PROPN, capitalization fallback).
    is_name = np.zeros(n, dtype=bool)
    for i, tok in enumerate(tokens):
        c = clean(tok)
        spacy_ids = [k for k in alignment[i] if k < len(doc)]
        is_propn = any(doc[k].pos_ == "PROPN" for k in spacy_ids)
        is_cap = c[:1].isupper() and c.isalpha()
        is_name[i] = (i > 0) and (is_propn or is_cap)

    # Syntactic trigger: a token whose parse marks it as taking an indirect
    # object (dative "to", or a verb with a dative/object dependent).
    io_trigger = np.zeros(n, dtype=bool)
    for i in range(n):
        for k in alignment[i]:
            if k >= len(doc):
                continue
            w = doc[k]
            if w.dep_ == "dative":
                io_trigger[i] = True
            elif w.pos_ == "VERB" and any(c.dep_ in ("dobj", "dative") for c in w.children):
                io_trigger[i] = True

    # Subject repetition: first name that repeats an earlier name.
    seen, rep, subj = set(), None, None
    for j in range(n):
        if is_name[j]:
            key = norm(tokens[j])
            if key in seen and rep is None:
                rep, subj = j, key
            seen.add(key)

    M = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        M[i, 0] = 1.0
        if i == 0:
            continue

        c = clean(tokens[i])
        names_upto = [j for j in range(i + 1) if is_name[j]]

        # Before any subject repetition: sink, but punctuation splits some mass
        # to earlier names (clause boundary behaviour).
        if rep is None or i <= rep:
            prior = [j for j in names_upto if j < i]
            if prior and not c.isalnum():
                M[i, 0] = 0.55
                share = 0.45 / len(prior)
                for j in prior:
                    M[i, j] += share
            continue

        if is_name[i] or not io_trigger[i]:
            continue

        # Indirect-object candidate: most recent name that is not the subject.
        others = [j for j in names_upto if norm(tokens[j]) != subj]
        if not others:
            continue
        other = others[-1]
        subj_idx = [j for j in names_upto if norm(tokens[j]) == subj]

        M[i, 0] = 0.3
        M[i, other] += 0.6
        for j in subj_idx:
            M[i, j] += 0.1 / len(subj_idx)

    M = apply_causal_mask(make_row_stochastic(np.clip(M, 0, None)))
    M = make_row_stochastic(M)
    return tokens, M
