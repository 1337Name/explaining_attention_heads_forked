def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    M = np.zeros((n, n), dtype=np.float64)

    # Sprint-level linguistic alignment, used only by the special-case handler below
    doc = spacy_parse(sentence)
    align = align_tokens_to_spacy(sentence, tokens, tokenizer)
    content_pos = {"VERB", "NOUN", "PROPN", "ADJ", "ADV", "PRON", "AUX"}

    for i in range(n):
        # Attention-sink behavior: most queries put mass on the first token
        M[i, 0] += 1.0

        # Self-attention
        M[i, i] += 0.5

        # Strong previous-token attention
        if i >= 1:
            M[i, i - 1] += 0.8

        # Punctuation (sentence/clause boundaries) attends strongly to the sink
        tok = tokens[i].replace("\u0120", "")
        is_punct = tok in {".", ",", "!", "?", "\"", "'"}
        if is_punct:
            M[i, 0] += 1.0

        # Special-case handler: content-word queries (verbs, nouns, adjectives,
        # pronouns, etc.) route most of their mass to the attention sink, which
        # the original code under-weights. Fires only for i >= 1 and non-punctuation
        # tokens; all other weights are unchanged.
        if i >= 1 and not is_punct:
            spacy_pos = {doc[k].pos_ for k in align[i] if k < len(doc)}
            if spacy_pos & content_pos:
                M[i, 0] += 4.0

        # Weak recency decay over earlier tokens
        for j in range(max(0, i - 4), i):
            M[i, j] += 0.05 * np.exp(-(i - j) / 2.0)

    M = apply_causal_mask(M)
    return tokens, make_row_stochastic(M)
