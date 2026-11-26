def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    if n == 0:
        return tokens, np.zeros((0, 0))

    doc = spacy_parse(sentence)
    aligned = align_tokens_to_spacy(sentence, tokens, tokenizer)
    pos = []
    for sids in aligned:
        pos.append(doc[sids[0]].pos_ if sids else "X")

    function_pos = {"DET", "PRON", "ADP", "CCONJ", "PART", "AUX", "SCONJ"}
    modifier_pos = {"CCONJ", "ADV", "ADJ", "PART"}
    noun_pos = {"NOUN", "PROPN"}

    M = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        # attention sink on first token
        M[i, 0] += 0.6
        # self and previous-token attention
        M[i, i] += 0.3
        if i > 0:
            M[i, i - 1] += 0.15

        # most recent noun and adjective before i
        j_noun = None
        j_adj = None
        for j in range(i - 1, -1, -1):
            if j_noun is None and pos[j] in noun_pos:
                j_noun = j
            if j_adj is None and pos[j] == "ADJ":
                j_adj = j
            if j_noun is not None and j_adj is not None:
                break

        # function words attend to the nearest noun (phrase head)
        if pos[i] in function_pos and j_noun is not None:
            M[i, j_noun] += 0.8

        # conjunctions/adverbs/adjectives attend to the nearest adjective
        if pos[i] in modifier_pos and j_adj is not None:
            M[i, j_adj] += 0.5

        # content words attend weakly to earlier identical or similar tokens
        if pos[i] in {"NOUN", "PROPN", "ADJ", "VERB", "ADV"}:
            for j in range(i):
                if tokens[j].lower() == tokens[i].lower() and j != i:
                    M[i, j] += 0.3

    M = apply_causal_mask(M)
    M = make_row_stochastic(M)
    return tokens, M
