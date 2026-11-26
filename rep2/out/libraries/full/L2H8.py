def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    doc = _get_nlp()(sentence)
    align = align_tokens_to_spacy(sentence, tokens, tokenizer)

    # Mark model tokens that overlap a spaCy VERB
    is_verb = [any(doc[k].pos_ == "VERB" for k in ids if k < len(doc))
               for ids in align]

    # Special-case anchors: model tokens overlapping an AUX, ADP, or VERB
    # (function-word / predicate anchors that the head tracks)
    anchor_pos = {"AUX", "ADP", "VERB"}
    is_anchor = [any(doc[k].pos_ in anchor_pos for k in ids if k < len(doc))
                 for ids in align]

    M = np.zeros((n, n), dtype=np.float64)
    last_verb = None
    last_anchor = None
    for i in range(n):
        # Special-case handler: attend to the most recent anchor strictly
        # before i. Computed before updating last_anchor with token i.
        if last_anchor is not None:
            M[i, last_anchor] += 0.3

        if is_verb[i]:
            last_verb = i  # a verb attends to itself via this rule
        # Syntactic component: attend to the most recent verb (clause predicate)
        if last_verb is not None:
            M[i, last_verb] += 0.5
        # Positional sink on the first token
        M[i, 0] += 0.3
        # Local components: self and previous token
        M[i, i] += 0.1
        if i > 0:
            M[i, i - 1] += 0.1
        # Small diffuse causal floor
        M[i, : i + 1] += 0.01

        if is_anchor[i]:
            last_anchor = i

    M = apply_causal_mask(M)
    M = make_row_stochastic(M)
    return tokens, M
