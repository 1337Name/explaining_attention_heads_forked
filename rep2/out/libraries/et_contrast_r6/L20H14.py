def predict_attention_map(sentence: str, tokenizer):
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    A = np.zeros((n, n), dtype=np.float64)
    if n == 0:
        return tokens, A

    doc = spacy_parse(sentence)
    al = align_tokens_to_spacy(sentence, tokens, tokenizer)

    # Which model tokens belong to a noun / proper noun
    is_noun = np.zeros(n, dtype=bool)
    for i in range(n):
        is_noun[i] = any(doc[k].pos_ in ("NOUN", "PROPN") for k in al[i] if k < len(doc))

    clean = [t.lstrip("\u2581") for t in tokens]

    # Positions that directly follow a "Box" token, i.e. box labels
    label_pos = [j for j in range(1, n) if clean[j - 1] == "Box" and not is_noun[j]]

    def entity_for_label(j):
        # nearest noun before the "Box" token: the item located in that box
        for k in range(j - 2, -1, -1):
            if is_noun[k]:
                return k
        return None

    # Default: most mass on the attention sink (first token)
    for i in range(n):
        if i == 0:
            A[i, 0] = 1.0
            continue
        A[i, 0] = 0.88
        # weak content-based component: earlier identical or embedding-similar tokens
        for j in range(1, i):
            sim = embedding_similarity(tokens, i, j, tokenizer)
            if clean[j] == clean[i]:
                A[i, j] += 0.02
            elif sim > 0.5 and is_noun[j]:
                A[i, j] += 0.01
        # tiny positional component on the previous token
        A[i, i - 1] += 0.01

    # Final-query behavior: the last box label is looked up in earlier
    # labels with the same identity, and the noun of that earlier item receives
    # most of the mass from the trailing tokens.
    if label_pos:
        query_label = label_pos[-1]
        query_id = clean[query_label]
        targets = []
        for j in label_pos[:-1]:
            if clean[j] == query_id:
                e = entity_for_label(j)
                if e is not None:
                    targets.append(e)
        if not targets:
            # fallback: nouns that are subjects of the clauses
            targets = [k for k in range(n) if is_noun[k]][:1]
        for i in range(max(0, n - 3), n):
            if i <= query_label:
                continue
            for t in targets:
                if t <= i:
                    A[i, t] += 0.6 / len(targets)
            A[i, 0] *= 0.5

    A = apply_causal_mask(A)
    A = make_row_stochastic(A)
    return tokens, A
