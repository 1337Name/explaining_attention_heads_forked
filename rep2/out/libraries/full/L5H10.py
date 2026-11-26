def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    if n == 0:
        return tokens, np.zeros((0, 0))

    # Coarse POS per model token from spaCy alignment
    doc = _get_nlp()(sentence)
    aligned = align_tokens_to_spacy(sentence, tokens, tokenizer)
    pos = []
    for sids in aligned:
        if sids:
            pos.append(doc[sids[0]].pos_)
        else:
            pos.append("X")
    is_noun = [p in ("NOUN", "PROPN") for p in pos]
    is_punct = [t.strip("\u0120") in (".", ",", "!", "?") for t in tokens]
    is_pron_or_func = [p in ("PRON", "DET", "ADP", "AUX", "PART", "CCONJ", "SCONJ")
                       for p in pos]

    # Special case: narrative opener ("Once upon a time ...", "Once there was ...").
    # In these texts the head keeps a strong sink on the first token throughout,
    # and self / repeat / noun-pull weights are weaker. Defaults reproduce the
    # original behaviour exactly when the pattern is absent.
    narrative = tokens[0].strip("\u0120").lower() == "once"
    sink_late = 0.5 if narrative else 0.05
    self_w = 0.05 if narrative else 0.2
    rep_w = 0.05 if narrative else 0.35
    noun_scale = 0.5 if narrative else 1.0

    raw = np.zeros((n, n), dtype=np.float64)
    last_noun = -1
    last_period = -1
    for i in range(n):
        # Base diffuse attention over the causal prefix
        raw[i, : i + 1] = 0.02

        # Sink on the first token, strongest near the start of the text
        sink = 0.6 if i < 4 else sink_late
        raw[i, 0] += sink

        # Self attention
        raw[i, i] += self_w

        # Repeated / embedding-similar earlier tokens
        for j in range(i):
            if tokens[j] == tokens[i]:
                raw[i, j] += rep_w
            elif (is_noun[i] or is_noun[j]) and embedding_similarity(tokens, i, j, tokenizer) > 0.6:
                raw[i, j] += 0.1

        # Function words, pronouns, verbs attend to most recent noun
        if last_noun >= 0 and last_noun < i:
            w = 0.25 if (is_pron_or_func[i] or not is_noun[i]) else 0.1
            raw[i, last_noun] += w * noun_scale

        # Punctuation and sentence structure attend to the previous period
        if is_punct[i] and last_period >= 0:
            raw[i, last_period] += 0.2
        if last_noun >= 0 and is_punct[i]:
            raw[i, last_noun] += 0.1

        # Update trackers after processing token i
        if is_noun[i]:
            last_noun = i
        if is_punct[i] and tokens[i].strip("\u0120") == ".":
            last_period = i

    mat = apply_causal_mask(raw)
    mat = make_row_stochastic(mat)
    return tokens, mat
