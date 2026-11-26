def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    M = np.zeros((n, n), dtype=np.float64)

    # --- special-case handler: function words / punctuation ---
    # Real attention from function-word rows is diffuse: it is weaker on
    # self and spreads onto earlier function words ("a", "was", ",", "the").
    FUNC_POS = {"DET", "ADP", "AUX", "PUNCT", "CCONJ", "SCONJ", "PART", "PRON"}
    is_func = [False] * n
    try:
        doc = _get_nlp()(sentence)
        alignment = align_tokens_to_spacy(sentence, tokens, tokenizer)
        for i in range(n):
            sids = alignment[i] if i < len(alignment) else []
            is_func[i] = any(doc[k].pos_ in FUNC_POS for k in sids)
    except Exception:
        pass

    for i in range(n):
        # attention sink on the first token
        M[i, 0] += 0.5
        # self-attention diagonal (weaker for function-word rows)
        M[i, i] += 0.4 if is_func[i] else 1.0
        # earlier tokens with the same identity (repeated content / article "a")
        for j in range(i):
            if tokens[j] == tokens[i]:
                M[i, j] += 1.5
        # diffuse spread onto earlier function words (special case only)
        if is_func[i]:
            for j in range(1, i):
                if is_func[j]:
                    M[i, j] += 0.5
        # weak previous-token component
        if i > 0:
            M[i, i - 1] += 0.2

    M = apply_causal_mask(M)
    M = make_row_stochastic(M)
    return tokens, M
