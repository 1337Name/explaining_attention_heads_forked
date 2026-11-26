def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    if n == 0:
        return tokens, np.zeros((0, 0))

    # Linguistic features via spaCy alignment (coarse POS per model token)
    doc = spacy_parse(sentence)
    alignment = align_tokens_to_spacy(sentence, tokens, tokenizer)
    pos = []
    for sids in alignment:
        pos.append(doc[sids[0]].pos_ if sids else "X")

    M = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        # 1. Attention sink on the first token (dominant pattern)
        M[i, 0] += 0.6

        # 2. Previous-token attention
        if i > 0:
            M[i, i - 1] += 0.5

        # 3. Self-attention
        M[i, i] += 0.2

        # 4. Punctuation tends to attend strongly to the sink
        t = tokens[i].lstrip("\u0120")
        if t in (".", ","):
            M[i, 0] += 0.3

        # 5. Repeated tokens attend to their most recent earlier occurrence
        for j in range(i - 1, 0, -1):
            if tokens[j] == tokens[i]:
                M[i, j] += 0.4
                break

        # 6. Pronouns attend back to the nearest preceding content word
        #    (e.g. "it" -> "fold", "he" -> "wrapped")
        if pos[i] == "PRON":
            for j in range(i - 1, -1, -1):
                if pos[j] in ("VERB", "NOUN", "PROPN"):
                    M[i, j] += 0.5
                    break

    # --- Special-case handler (added) ---------------------------------
    # 7. Sink dominance: in real attention the first token absorbs most
    #    mass in later positions, while the previous-token and self edges
    #    are much weaker. Boost the sink only for positions past the
    #    first two tokens; earlier rows are left untouched.
    SINK_BOOST = 1.5
    # 8. Content words (nouns/proper nouns) often link to the nearest
    #    preceding verb (e.g. "tree" -> "cut", "paper" -> "threw").
    VERB_LINK_W = 0.3
    for i in range(n):
        if i >= 2:
            M[i, 0] += SINK_BOOST
        if pos[i] in ("NOUN", "PROPN"):
            for j in range(i - 1, -1, -1):
                if pos[j] == "VERB":
                    M[i, j] += VERB_LINK_W
                    break

    M = apply_causal_mask(M)
    return tokens, make_row_stochastic(M)
