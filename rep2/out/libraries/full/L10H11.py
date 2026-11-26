def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    if n == 0:
        return tokens, np.zeros((0, 0))

    articles = {"Ġa", "Ġan", "Ġthe", "ĠThe", "ĠA", "a", "the", "The", "An", "an"}
    function_words = {"Ġto", "Ġin", "Ġon", "Ġwith", "Ġfor", "Ġand", "Ġwas",
                      "Ġwere", "Ġhad", "Ġit", "ĠIt", "ĠHe", "ĠShe", "ĠThey",
                      "Ġof", "Ġat", "Ġby", "Ġthere", "Ġthen", "Ġthat"}
    boundary_punct = {".", ",", "!", "?", '!"', '?"', '."', ',"'}

    # Targeted sink boost: in most rows the real head puts ~0.9 of its mass on
    # token 0. Only articles that directly follow punctuation (sentence-initial
    # "The"/"A" after a period) keep the original sink weight, because those
    # rows look back at the preceding punctuation instead.
    SINK_BOOST = 12.0
    SINK_BASE = 2.0

    M = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        # Attention sink on the first token (boosted except in the special case)
        sink_w = SINK_BASE
        special = (i > 0 and tokens[i] in articles and tokens[i - 1] in boundary_punct)
        if i > 0 and not special:
            sink_w = SINK_BOOST
        M[i, 0] += sink_w
        # Self-attention
        M[i, i] += 1.0
        # Previous-token attention
        if i > 0:
            w = 1.0
            if tokens[i] in articles:
                w = 3.0
            elif tokens[i] in function_words:
                w = 1.5
            M[i, i - 1] += w
        # Articles/adjectives tend to look back at a nearby content word
        if i > 1 and tokens[i - 1] in articles:
            M[i, i - 2] += 0.5
        # Weak diffuse causal background
        M[i, : i + 1] += 0.05

    M = apply_causal_mask(M)
    M = make_row_stochastic(M)
    return tokens, M
