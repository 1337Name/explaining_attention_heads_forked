def predict_attention_map(sentence: str, tokenizer):
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    if n == 0:
        return tokens, np.zeros((0, 0))

    # Syntactic heads via spaCy, mapped onto model tokens
    doc = spacy_parse(sentence)
    tok_to_sp = align_tokens_to_spacy(sentence, tokens, tokenizer)
    sp_to_tok = align_spacy_to_tokens(sentence, tokens, tokenizer)

    head_of_tok = [None] * n
    for i in range(n):
        if not tok_to_sp[i]:
            continue
        k = tok_to_sp[i][0]
        h = doc[k].head.i
        if h == k or h >= len(sp_to_tok) or not sp_to_tok[h]:
            continue
        # choose the last model token covering the head word
        head_of_tok[i] = sp_to_tok[h][-1]

    # Coarse POS per model token (used only by the special-case handler)
    FUNCTION_POS = {"VERB", "AUX", "DET", "ADP", "PRON", "CCONJ", "SCONJ", "PART", "PUNCT"}
    CONTENT_POS = {"NOUN", "PROPN", "NUM", "ADJ"}
    pos_of_tok = [None] * n
    for i in range(n):
        if tok_to_sp[i]:
            pos_of_tok[i] = doc[tok_to_sp[i][0]].pos_

    M = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        # Attention sink on the first token (strongest in the examples)
        if i == 0:
            M[i, 0] = 1.0
            continue
        M[i, 0] += 0.45
        # Previous-token bias
        M[i, i - 1] += 0.20
        # Self-attention (weak)
        M[i, i] += 0.08
        # Syntactic head link (dependency-based)
        h = head_of_tok[i]
        if h is not None and h <= i:
            M[i, h] += 0.15
        # Light diffuse attention over the causal prefix
        M[i, : i + 1] += 0.12 / (i + 1)

        # --- Special case: POS-dependent sink strength ---
        # Function-like tokens (verbs, determiners, prepositions, pronouns,
        # punctuation) strongly defer to the first token; content nouns,
        # adjectives and numbers keep more of their mass locally.
        p = pos_of_tok[i]
        if p in FUNCTION_POS:
            M[i, 0] += 0.40
        elif p in CONTENT_POS:
            shift = min(0.20, M[i, 0])
            M[i, 0] -= shift
            M[i, i] += shift

    M = apply_causal_mask(M)
    M = make_row_stochastic(M)
    return tokens, M
