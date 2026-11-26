def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    if n == 0:
        return tokens, np.zeros((0, 0))

    # Mark model tokens that are nominal (proper nouns / nouns) via spaCy alignment.
    doc = _get_nlp()(sentence)
    fwd = align_tokens_to_spacy(sentence, tokens, tokenizer)
    is_noun = np.zeros(n, dtype=bool)
    for ti, sids in enumerate(fwd):
        for si in sids:
            if si < len(doc) and doc[si].pos_ in ("PROPN", "NOUN"):
                is_noun[ti] = True

    # Clause boundary: first comma/period (the head attends to the first clause
    # before the boundary, then the second clause reads from it).
    boundary = n
    for k, t in enumerate(tokens):
        clean = t.replace("\u0120", "").strip()
        if clean in (",", ".", ";") and k > 0:
            boundary = k
            break

    # NEW: a very short sentence-initial intro ("Then,") is not a real clause.
    # Split at the next delimiter instead, so the main clause is handled correctly.
    if boundary <= 2 and boundary < n:
        new_boundary = n
        for k in range(boundary + 1, n):
            clean = tokens[k].replace("\u0120", "").strip()
            if clean in (",", ".", ";"):
                new_boundary = k
                break
        boundary = new_boundary

    # NEW: when a clause split exists, the head keeps reading the sentence-initial
    # token (the discourse/subordinator sink) from the second clause onward.
    has_split = boundary < n

    M = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(i + 1):
            s = 0.05  # small diffuse baseline
            # Positional sink on the first token for the opening clause
            if j == 0:
                s += 3.0 if i <= boundary else 0.2
                # NEW: sentence-initial sink persists into the second clause
                if has_split and i > boundary:
                    s += 3.0
            # Self and previous-token components
            if j == i:
                s += 0.5
            if j == i - 1:
                s += 0.2
            # In the second clause, read from nominal content in the first clause
            if i > boundary and j < boundary and j > 0:
                if is_noun[j]:
                    s += 1.0
                else:
                    s += 0.15
            # Within the second clause, attend somewhat to nouns seen so far
            if i > boundary and j >= boundary and is_noun[j]:
                s += 0.3

            # NEW special-case handler: fires only for sentences with a clause split.
            # Second clause: near-total lock onto the sentence-initial token, and
            # suppress self/content-to-content attention.
            # First clause of a split sentence: slightly stronger sink, less diffuse.
            if has_split:
                if i > boundary:
                    if j == 0:
                        s += 10.0
                    else:
                        s *= 0.35
                else:
                    if j == 0:
                        s += 1.5
                    else:
                        s *= 0.7

            M[i, j] = s

    M = apply_causal_mask(M)
    M = make_row_stochastic(M)
    return tokens, M
