def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    if n == 0:
        return tokens, np.zeros((0, 0))

    # spaCy-based features aligned to model tokens
    doc = spacy_parse(sentence)
    align = align_tokens_to_spacy(sentence, tokens, tokenizer)

    # Named-entity mentions: PROPN model tokens; contiguous PROPN tokens form one entity
    is_name = np.zeros(n, dtype=bool)
    # Function-like tokens (punctuation, conjunctions, adpositions, particles)
    # where the head's sink weakens and attention disperses to earlier names
    is_func = np.zeros(n, dtype=bool)
    FUNC_POS = {"PUNCT", "CCONJ", "ADP", "PART"}
    for i, sids in enumerate(align):
        if any(doc[k].pos_ == "PROPN" for k in sids):
            is_name[i] = True
        if any(doc[k].pos_ in FUNC_POS for k in sids):
            is_func[i] = True

    ent_id = [-1] * n
    ent_text = {}
    cur = -1
    prev_name = False
    for i in range(n):
        if is_name[i]:
            if not prev_name:
                cur += 1
                ent_text[cur] = ""
            ent_id[i] = cur
            ent_text[cur] += tokens[i].lstrip("\u0120").lower()
        prev_name = is_name[i]

    SINK = 5.5         # first token absorbs most attention on ordinary rows
    SINK_DROP = 2.0    # sink weakens on function-like rows
    BASE = -1.0        # ordinary tokens receive little weight
    NAME_BASE = -0.5   # earlier names get little weight on ordinary rows
    AMBIG_SAME = 0.5   # on ambiguous rows: earlier mentions of the current entity
    AMBIG_OTHER = 1.5  # on ambiguous rows: earlier entities differing from current
    DECAY = 0.05       # mild recency decay for names

    logits = np.zeros((n, n))
    for i in range(n):
        # Name rows keep the strong sink; function-like rows disperse attention
        ambig = 1.0 if (is_func[i] and not is_name[i]) else 0.0
        row = np.full(i + 1, BASE)
        row[0] = SINK - SINK_DROP * ambig

        # Entity of the most recent name at or before position i
        cur_ent = None
        for j in range(i, -1, -1):
            if is_name[j]:
                cur_ent = ent_id[j]
                break

        for j in range(1, i + 1):
            if not is_name[j]:
                continue
            same = (cur_ent is not None and
                    ent_text[ent_id[j]] == ent_text[cur_ent])
            boost = AMBIG_SAME if same else AMBIG_OTHER
            s = NAME_BASE + ambig * boost - DECAY * (i - j)
            row[j] = s

        m = row.max()
        logits[i, : i + 1] = np.exp(row - m)

    mat = make_row_stochastic(apply_causal_mask(logits))
    return tokens, mat
