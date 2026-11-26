def predict_attention_map(sentence: str, tokenizer):
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    doc = spacy_parse(sentence)
    align = align_tokens_to_spacy(sentence, tokens, tokenizer)

    pos = [doc[a[0]].pos_ if a else "X" for a in align]
    clean = [t.lstrip("\u2581").lower() for t in tokens]

    is_punct = [(not c.isalnum()) and c != "" for c in clean]
    is_noun = [p in ("NOUN", "PROPN") for p in pos]
    is_content = [p in ("NOUN", "PROPN", "VERB", "ADJ") for p in pos]
    is_func = [(p in ("DET", "PUNCT", "AUX", "ADP", "PART", "CCONJ", "SCONJ", "PRON", "X"))
               or is_punct[i] for i, p in enumerate(pos)]

    # Logit design (rebalanced): a thin background over all causal keys so that
    # the BOS sink does not absorb most of the mass, a moderate sink, and bumps
    # that are large enough (relative to the background) to pull real attention.
    SINK = 1.5          # BOS sink logit
    BASE = -3.5         # background logit for any causal key (thin)
    PREV_BUMP = 2.5     # recency bump toward the previous token
    REPEAT_BUMP = 3.0   # earlier occurrence of the same / embedding-similar content token
    NOUN_BUMP = 3.0     # function tokens pull toward the nearest earlier noun (clause subject)
    SELF_BUMP = 2.5     # punctuation self-attention
    NOUN_DECAY = 6.0    # slower decay so the clause subject stays reachable
    SIM_THRESH = 0.6

    logits = np.full((n, n), -np.inf)
    for i in range(n):
        logits[i, 0] = SINK
        for j in range(1, i + 1):
            s = BASE
            d = i - j

            # Recency: attend to the previous token
            if d == 1:
                s = max(s, BASE + PREV_BUMP)

            # Punctuation attends to itself
            if j == i and is_punct[i]:
                s = max(s, BASE + SELF_BUMP)

            # Function tokens attend to earlier nouns, weighted by proximity
            if is_func[i] and is_noun[j]:
                w = NOUN_BUMP * np.exp(-(d - 1) / NOUN_DECAY)
                if is_punct[i]:
                    w *= 0.5
                s = max(s, BASE + w)

            # Content tokens attend to earlier identical or embedding-similar content tokens
            if j < i and is_content[i] and is_content[j] and not is_punct[i]:
                if clean[j] == clean[i] and clean[i] != "" and pos[i] != "PROPN":
                    s = max(s, BASE + REPEAT_BUMP)
                elif embedding_similarity(tokens, i, j, tokenizer) > SIM_THRESH:
                    s = max(s, BASE + 0.5 * REPEAT_BUMP)

            logits[i, j] = s

    mx = np.max(logits, axis=1, keepdims=True)
    e = np.exp(logits - mx)
    e[~np.isfinite(logits)] = 0.0
    mat = e / e.sum(axis=1, keepdims=True)

    mat = apply_causal_mask(mat)
    mat = make_row_stochastic(mat)
    return tokens, mat
