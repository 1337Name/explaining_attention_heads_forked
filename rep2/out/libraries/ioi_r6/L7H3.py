def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    if n == 0:
        return tokens, np.zeros((0, 0))

    # Identify proper nouns (names) and sentence punctuation via spaCy alignment
    try:
        doc = _get_nlp()(sentence)
        fwd = align_tokens_to_spacy(sentence, tokens, tokenizer)
        is_name = np.zeros(n, dtype=bool)
        is_punct = np.zeros(n, dtype=bool)
        for ti, sids in enumerate(fwd):
            for si in sids:
                if si < len(doc):
                    if doc[si].pos_ == "PROPN":
                        is_name[ti] = True
                    if doc[si].pos_ == "PUNCT":
                        is_punct[ti] = True
    except Exception:
        is_name = np.array([t.lstrip("\u0120")[:1].isupper() for t in tokens])
        is_punct = np.array([t.lstrip("\u0120") in {",", ".", "!", "?"} for t in tokens])

    # Clause-final verbs / prepositions in the last part of the sentence get
    # extra attention toward earlier names (recipient/subject lookup).
    name_idx = [j for j in range(n) if is_name[j]]
    tail_start = int(0.6 * n)

    # NEW: narrative pattern -- sentence opens with a non-name (e.g. "When",
    # "Then,") and introduces >=2 names. In this case the head acts as a
    # strong sink on token 0 and name-to-name attention is much weaker.
    sink_mode = (n > 1) and (not is_name[0]) and (len(name_idx) >= 2)
    name_scale = 0.25 if sink_mode else 1.0

    logits = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        # Strong attention sink on the first token
        logits[i, 0] += 2.0
        # Self and previous-token attention
        logits[i, i] += 1.0
        if i - 1 >= 0:
            logits[i, i - 1] += 0.8
        # Punctuation attends to the sentence start / clause boundaries
        if is_punct[i]:
            logits[i, 0] += 0.8
        # Names attend to earlier names (contrast between the two people)
        if is_name[i]:
            for j in name_idx:
                if j < i:
                    logits[i, j] += 1.2 * name_scale
        # Later tokens look back at names, favouring the most recent
        # occurrence (subject/indirect-object tracking)
        elif i >= tail_start:
            for j in name_idx:
                if j < i:
                    logits[i, j] += 0.6 + 0.4 * (j / max(i, 1))
        # Mild general attention to tokens immediately before the current one
        for j in range(max(0, i - 4), i):
            logits[i, j] += 0.1

        # NEW: in narrative mode, later tokens sink strongly onto the opener
        if sink_mode and i >= 1:
            logits[i, 0] += 1.5

    # NEW: narrative-mode refinement (only fires when sink_mode is True).
    # Function words in the tail stop sinking onto the opener, content words
    # keep it, conjunctions look back at the first names, and repeated
    # tokens copy from their earlier occurrences.
    if sink_mode:
        clean = [t.lstrip("\u0120") for t in tokens]
        try:
            doc_r = _get_nlp()(sentence)
            fwd_r = align_tokens_to_spacy(sentence, tokens, tokenizer)
            pos = []
            for sids in fwd_r:
                p = "X"
                for si in sids:
                    if si < len(doc_r):
                        p = doc_r[si].pos_
                        break
                pos.append(p)
        except Exception:
            pos = ["X"] * n
        func_pos = {"ADP", "CCONJ", "PART", "PUNCT", "SCONJ"}
        for i in range(1, n):
            if pos[i] in func_pos or clean[i] in {"to", "and"}:
                logits[i, 0] -= 1.0
            else:
                logits[i, 0] += 0.5
            if clean[i] in {"and", "to"} or pos[i] == "CCONJ":
                for j in name_idx:
                    if j < i:
                        logits[i, j] += 0.8
            if clean[i]:
                for j in range(i):
                    if clean[j] == clean[i]:
                        logits[i, j] += 1.0

    # Convert to nonnegative weights, apply causal mask, normalize rows
    weights = np.exp(logits - logits.max(axis=1, keepdims=True))
    matrix = apply_causal_mask(weights)
    matrix = make_row_stochastic(matrix)
    return tokens, matrix
