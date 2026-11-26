def predict_attention_map(sentence: str, tokenizer):
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    matrix = np.zeros((n, n), dtype=np.float64)
    if n == 0:
        return tokens, matrix
    matrix[0, 0] = 1.0

    doc = spacy_parse(sentence)
    aligned = align_tokens_to_spacy(sentence, tokens, tokenizer)
    sp2m = align_spacy_to_tokens(sentence, tokens, tokenizer)

    clean = [t.lstrip("\u0120").strip().lower() for t in tokens]
    is_punct = [all(not ch.isalnum() for ch in c) for c in clean]

    # Per-token linguistic features
    is_name = np.zeros(n, dtype=bool)
    is_verb = np.zeros(n, dtype=bool)
    head_model = np.full(n, -1, dtype=int)   # model index of syntactic head
    clause = np.zeros(n, dtype=int)
    current_clause = 0
    for i in range(n):
        clause[i] = current_clause
        if clean[i] in (".", "!", "?"):
            current_clause += 1
        sids = aligned[i]
        if sids:
            w = doc[sids[0]]
            is_name[i] = (w.pos_ == "PROPN")
            is_verb[i] = w.pos_ in ("VERB", "AUX")
            h = w.head.i
            if h != w.i and sp2m[h]:
                head_model[i] = sp2m[h][0]

    # Logit-based attention: the first token is a fixed-strength sink; every
    # other token gets a logit from general cues. Strong matches pull mass away
    # from the sink, weak ones leave it there.
    SINK_LOGIT = 2.5
    BASE = -1.5

    for i in range(1, n):
        logits = np.zeros(i + 1, dtype=np.float64)
        logits[0] = SINK_LOGIT
        for j in range(1, i + 1):
            s = BASE
            # Local context: previous token
            if j == i - 1:
                s += 0.8
            # Named entities / proper nouns: stronger when from an earlier clause
            if is_name[j]:
                s += 1.0 if clause[j] < clause[i] else 0.4
            # Verbs / auxiliaries as predicates
            if is_verb[j]:
                s += 0.6
            # Syntactic head of the query token
            if j == head_model[i]:
                s += 1.0
            # Exact repetition of a content token
            if clean[j] == clean[i] and not is_punct[i]:
                s += 1.0
            # Induction-like: token j follows an earlier copy of the query token
            if j >= 2 and clean[j - 1] == clean[i] and not is_punct[i]:
                s += 1.0
            # Morphological / semantic relatives in embedding space
            if j != i:
                sim = embedding_similarity(tokens, i, j, tokenizer)
                s += 2.0 * max(0.0, sim - 0.2)
            # Recency decay
            s -= 0.05 * (i - j)
            logits[j] = s

        logits -= logits.max()
        probs = np.exp(logits)
        probs /= probs.sum()
        matrix[i, : i + 1] = probs

    matrix = apply_causal_mask(matrix)
    matrix = make_row_stochastic(matrix)
    return tokens, matrix
