def predict_attention_map(sentence: str, tokenizer):
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    if n == 0:
        return tokens, np.zeros((0, 0))

    # Part-of-speech tag for each model token, via spaCy alignment
    doc = spacy_parse(sentence)
    a2t = align_spacy_to_tokens(sentence, tokens, tokenizer)
    pos = [""] * n
    for si, tis in enumerate(a2t):
        for ti in tis:
            if ti < n:
                pos[ti] = doc[si].pos_

    clean = [t.lstrip("\u0120") for t in tokens]
    is_punct = [c in {".", "!", "?"} for c in clean]
    is_noun = [p in ("NOUN", "PROPN") for p in pos]
    is_func = [p in ("DET", "ADJ", "ADP", "VERB", "PRON", "AUX", "ADV") for p in pos]

    M = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        # Attention sink on the first token (strong for the opening tokens)
        M[i, 0] += 1.0 if i <= 3 else 0.3
        # Self and previous-token attention
        M[i, i] += 0.3
        if i > 0:
            M[i, i - 1] += 0.15

        # Nearest previous noun: determiners/adjectives/verbs look back to it
        nearest_noun = None
        for j in range(i - 1, -1, -1):
            if is_noun[j]:
                nearest_noun = j
                break
        if nearest_noun is not None and is_func[i]:
            M[i, nearest_noun] += 0.8

        for j in range(i + 1):
            # Sentence-final punctuation is a common target
            if is_punct[j]:
                M[i, j] += 0.25
            # Nouns are moderately attractive
            if is_noun[j]:
                M[i, j] += 0.2
            # Repeated or semantically related tokens
            if j != i and j > 0:
                sim = embedding_similarity(tokens, i, j, tokenizer)
                if sim > 0.5:
                    M[i, j] += 0.5 * sim

    # --- Special case: narrative sink pattern ---
    # Fires only for multi-token narratives opening with a word token. The head
    # then sends most mass to the first token, with content-based lookups
    # strongly damped (repeated/noun targets get little real attention).
    if n > 3 and not is_punct[0]:
        for i in range(1, n):
            sink_extra = 2.5 if i > 3 else 0.0
            # Scale all non-sink entries of this row down
            row_other = M[i, 1:].copy()
            M[i, 1:] = row_other * 0.4
            M[i, 0] += sink_extra

    M = apply_causal_mask(M)
    M = make_row_stochastic(M)
    return tokens, M
