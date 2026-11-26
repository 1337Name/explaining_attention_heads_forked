def predict_attention_map(sentence: str, tokenizer):
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    if n == 0:
        return tokens, np.zeros((0, 0))

    # Linguistic features per model token (via spaCy alignment)
    doc = spacy_parse(sentence)
    align = align_tokens_to_spacy(sentence, tokens, tokenizer)
    clean = [t.lstrip("\u0120").strip().lower() for t in tokens]

    is_name = np.zeros(n, dtype=bool)     # proper noun / capitalized non-initial token
    is_content = np.zeros(n, dtype=bool)  # common or proper noun
    is_punct = np.zeros(n, dtype=bool)
    is_pred = np.zeros(n, dtype=bool)     # predicate-like / relational token
    # Query gate: how strongly this position looks up earlier referents.
    qgate = np.full(n, 0.5)
    for i, sids in enumerate(align):
        pos = [doc[s].pos_ for s in sids if s < len(doc)]
        if "PROPN" in pos:
            is_name[i] = True
        if any(p in ("NOUN", "PROPN") for p in pos):
            is_content[i] = True
        if pos and all(p == "PUNCT" for p in pos):
            is_punct[i] = True
        if any(p in ("VERB", "AUX", "ADP", "PART") for p in pos):
            is_pred[i] = True
            qgate[i] = 1.0
        if any(p in ("NOUN", "PROPN") for p in pos) and not is_pred[i]:
            qgate[i] = 0.2
        raw = tokens[i].lstrip("\u0120").strip()
        if i > 0 and raw[:1].isupper():
            is_name[i] = True
            qgate[i] = min(qgate[i], 0.2)

    # Key-side repetition: a name key j is "repeated" if the same surface
    # form occurs at least twice in tokens[:i+1]; the latest occurrence is
    # a stronger key than an earlier one.
    REP_LATEST = 3.8
    REP_EARLIER = 3.0

    logits = np.full((n, n), -np.inf)
    for i in range(n):
        # Sink on the first token. Names rest on it less than before;
        # punctuation rests on it less; predicates keep a high sink share.
        sink = np.log(max(i, 1)) + 1.6
        if is_name[i]:
            sink += 0.4
        if is_punct[i]:
            sink -= 1.0
        logits[i, 0] = sink

        prefix_positions = {}
        for k in range(i + 1):
            prefix_positions.setdefault(clean[k], []).append(k)

        for j in range(1, i + 1):
            s = 0.0
            if is_name[j]:
                s += 0.2
                occ = prefix_positions.get(clean[j], [])
                if len(occ) >= 2:
                    rep = REP_LATEST if j == max(occ) else REP_EARLIER
                    s += qgate[i] * rep
            if is_content[j]:
                s += 0.2
                # Name queries diffuse over recent content in the clause
                if is_name[i]:
                    s += 0.5 * np.exp(-(i - j) / 4.0)
            if j == i - 1:
                s += 0.4  # previous-token component
            if j == i:
                s -= 1.0  # self-key is weak for this head
            logits[i, j] = s

    # Row-wise softmax over the causal window
    attn = np.zeros((n, n))
    for i in range(n):
        row = logits[i, : i + 1]
        row = row - row.max()
        e = np.exp(row)
        attn[i, : i + 1] = e / e.sum()

    attn = apply_causal_mask(attn)
    attn = make_row_stochastic(attn)
    return tokens, attn
