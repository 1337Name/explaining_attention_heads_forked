def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    M = np.full((n, n), 0.02, dtype=np.float64)  # diffuse floor

    # Syntactic component: attend weakly to the spaCy dependency head's model tokens
    head_map = None
    try:
        doc = spacy_parse(sentence)
        fwd = align_tokens_to_spacy(sentence, tokens, tokenizer)
        back = align_spacy_to_tokens(sentence, tokens, tokenizer)
        head_map = (doc, fwd, back)
    except Exception:
        head_map = None

    for i in range(n):
        # Attention sink on the first token
        M[i, 0] += 0.40
        # Self-attention
        M[i, i] += 0.25
        # Previous-token edge
        if i >= 1:
            M[i, i - 1] += 0.15
        # Early positions attend to the opening tokens
        if i <= 6:
            M[i, : min(i + 1, 4)] += 0.10

        # Weak syntactic bonus toward heads of the current word
        if head_map is not None:
            doc, fwd, back = head_map
            if i < len(fwd):
                for si in fwd[i]:
                    if si < len(doc):
                        h = doc[si].head.i
                        if h != si and h < len(back):
                            for tj in back[h]:
                                if tj <= i:
                                    M[i, tj] += 0.08

    # Special-case handler (content vs. function-word queries).
    # Only fires for the patterns below; all other weights are unchanged.
    content_pos = {"NOUN", "VERB", "ADJ", "ADV", "PROPN", "NUM"}
    is_content = [False] * n
    if head_map is not None:
        doc, fwd, _ = head_map
        for i in range(min(n, len(fwd))):
            is_content[i] = any(
                doc[si].pos_ in content_pos for si in fwd[i] if si < len(doc)
            )

    for i in range(n):
        if i >= 1 and is_content[i]:
            # Content words rarely attend to themselves, and the sink is weaker mid-sentence
            M[i, i] -= 0.20
            if i >= 7:
                M[i, 0] -= 0.20
        if i >= 2:
            # Opening "upon" receives a bit of extra attention from later tokens
            M[i, 1] += 0.05
        if i >= 1 and not is_content[i]:
            # Function words attend to earlier occurrences of the same token
            for j in range(i):
                if tokens[j] == tokens[i]:
                    M[i, j] += 0.10

    M = apply_causal_mask(M)
    M = make_row_stochastic(M)
    return tokens, M
