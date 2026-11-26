def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    if n == 0:
        return tokens, np.zeros((0, 0))

    doc = spacy_parse(sentence)
    # model token i -> spaCy token indices it overlaps
    tok_to_sp = align_tokens_to_spacy(sentence, tokens, tokenizer)
    # spaCy token index -> model token indices covering it
    sp_to_tok = align_spacy_to_tokens(sentence, tokens, tokenizer)

    # Model-token indices belonging to subject words (nsubj / nsubjpass)
    subj_tok = set()
    for w in doc:
        if w.dep_ in ("nsubj", "nsubjpass"):
            for t in sp_to_tok[w.i]:
                subj_tok.add(t)

    M = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        # Part-of-speech of the spaCy token this model token falls on
        sp_ids = [k for k in (tok_to_sp[i] if i < len(tok_to_sp) else []) if k < len(doc)]
        pos = doc[sp_ids[0]].pos_ if sp_ids else ""

        # Self-attention (content words attend to themselves much less)
        self_w = 0.12 if pos in ("NOUN", "PROPN", "ADJ", "VERB") else 0.30
        M[i, i] += self_w
        # Attention sink on the first token
        M[i, 0] += 0.25

        # Sentence-opening handler: early tokens strongly attend to the opening token
        if 0 < i <= 3:
            M[i, 0] += 0.30

        # Local previous-token bias
        if i > 0:
            M[i, i - 1] += 0.15

        # Function-word handler: determiners/prepositions skip back two tokens
        if pos in ("DET", "ADP") and i >= 2:
            M[i, i - 2] += 0.15

        # Weak recency decay
        for j in range(i + 1):
            M[i, j] += 0.02 * np.exp(-(i - j) / 5.0)

        # Syntactic head attention: word attends to the first model token of its head
        for k in tok_to_sp[i] if i < len(tok_to_sp) else []:
            if k >= len(doc):
                continue
            h = doc[k].head.i
            if h != k and h < len(sp_to_tok):
                for j in sp_to_tok[h]:
                    if j <= i:
                        M[i, j] += 0.20

        # Sentence subject attention
        for j in subj_tok:
            if j <= i:
                M[i, j] += 0.10

    M = apply_causal_mask(M)
    return tokens, make_row_stochastic(M)
