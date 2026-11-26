def predict_attention_map(sentence: str, tokenizer):
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    raw = np.zeros((n, n), dtype=np.float64)
    if n == 0:
        return tokens, raw
    doc = spacy_parse(sentence)
    align = align_tokens_to_spacy(sentence, tokens, tokenizer)

    # coarse POS per model token (first overlapping spaCy token)
    pos = []
    for sids in align:
        pos.append(doc[sids[0]].pos_ if sids else "X")

    clean = [t.lstrip("\u2581").lower() for t in tokens]
    is_word = [bool(c) and any(ch.isalpha() for ch in c) for c in clean]
    is_punct = [bool(c) and not is_word[j] for j, c in enumerate(clean)]
    noun_idx = [j for j in range(n)
                if pos[j] in ("NOUN", "PROPN") and is_word[j]]

    # Verb/adposition-like function words: attend strongly to the clause's noun
    CLAUSE_FUNC = ("AUX", "VERB", "ADP", "PART", "SCONJ", "CCONJ")
    # Determiners/pronouns/modifiers: weaker link to the nearest noun
    NOUN_LINK_FUNC = ("DET", "PRON", "ADJ", "NUM")

    raw[0, 0] = 1.0

    for i in range(1, n):
        prev_nouns = [j for j in noun_idx if j < i]
        last_noun = prev_nouns[-1] if prev_nouns else None
        near_noun = last_noun is not None and i - last_noun <= 6

        # Sink share and share sent to the nearest preceding noun depend on token class
        if is_punct[i]:
            sink, noun_w = 0.80, 0.08
        elif pos[i] in CLAUSE_FUNC and is_word[i]:
            sink, noun_w = 0.60, 0.25
        elif pos[i] in NOUN_LINK_FUNC and is_word[i]:
            sink, noun_w = 0.62, 0.12
        else:
            sink, noun_w = 0.78, 0.0

        raw[i, 0] = sink
        if near_noun and noun_w > 0:
            raw[i, last_noun] += noun_w

        # Remaining mass: mostly the previous token, some self
        rest = max(0.0, 1.0 - sink - noun_w)
        raw[i, i - 1] += 0.6 * rest
        raw[i, i] += 0.4 * rest

        # Nouns attend to a directly preceding modifier/determiner
        if pos[i] in ("NOUN", "PROPN") and is_word[i] and i >= 2:
            if pos[i - 1] in NOUN_LINK_FUNC:
                raw[i, i - 1] += 0.10

    raw = apply_causal_mask(raw)
    mat = make_row_stochastic(raw)
    return tokens, mat
