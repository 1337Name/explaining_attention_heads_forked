def predict_attention_map(sentence: str, tokenizer):
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    if n == 0:
        return tokens, np.zeros((0, 0))

    # Map each model token to a coarse spaCy POS tag
    doc = _get_nlp()(sentence)
    aligned = align_tokens_to_spacy(sentence, tokens, tokenizer)
    pos = []
    for sids in aligned:
        if sids:
            pos.append(doc[sids[0]].pos_)
        else:
            pos.append("X")

    content = {"NOUN", "VERB", "PROPN", "ADJ"}
    function = {"DET", "ADP", "CCONJ", "SCONJ", "PART", "AUX", "PRON", "PUNCT", "SPACE", "X"}
    # Function words that bind to a nearby content word (phrase-local links)
    local_link_pos = {"DET", "ADP", "AUX", "PART", "CCONJ", "SCONJ"}

    M = np.zeros((n, n), dtype=np.float64)

    for i in range(n):
        # Attention sink on the first token
        # [special case] phrase-internal function words rely less on the sink
        local_link = pos[i] in local_link_pos and i > 0
        M[i, 0] += 0.10 if local_link else 0.30

        # Local positional component
        M[i, i] += 0.12
        if i > 0:
            M[i, i - 1] += 0.15

        # [special case] phrase-internal function words link to the nearest
        # content word within a short window
        if local_link:
            for j in range(i - 1, max(-1, i - 5), -1):
                if pos[j] in content:
                    M[i, j] += 0.35
                    break

        # Function words / punctuation attend to nearest preceding content word
        if pos[i] in function or tokens[i] in (",", ".", "\u010a"):
            for j in range(i - 1, -1, -1):
                if pos[j] in content:
                    M[i, j] += 0.50
                    break

        # Content words attend weakly to nearest earlier noun/verb head
        if pos[i] in content:
            for j in range(i - 1, -1, -1):
                if pos[j] in ("NOUN", "PROPN", "VERB"):
                    M[i, j] += 0.20
                    break

        # Repeats and embedding-similar earlier tokens
        for j in range(i):
            if tokens[j] == tokens[i] and j != i:
                M[i, j] += 0.25
            elif pos[i] in content or pos[j] in content:
                sim = embedding_similarity(tokens, i, j, tokenizer)
                if sim > 0.35:
                    M[i, j] += 0.15 * sim

    M = apply_causal_mask(M)
    M = make_row_stochastic(M)
    return tokens, M
