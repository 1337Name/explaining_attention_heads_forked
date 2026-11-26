def predict_attention_map(sentence: str, tokenizer):
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    M = np.zeros((n, n), dtype=np.float64)

    # spaCy POS per model token (first overlapping spaCy token)
    doc = spacy_parse(sentence)
    aligned = align_tokens_to_spacy(sentence, tokens, tokenizer)
    pos = []
    for sids in aligned:
        if sids:
            pos.append(doc[sids[0]].pos_)
        else:
            pos.append("X")

    clean = [t.lstrip("\u0120").lower() for t in tokens]
    func_words = {"to", "on", "a", "be", "the", "in", "of", "and"}
    boundary_words = (",", ".", "!", "?")

    for i in range(n):
        # 1. Attention sink on first token (strong in examples)
        if i > 0:
            M[i, 0] += 0.5
        # 2. Previous-token attention
        if i >= 1:
            M[i, i - 1] += 0.3
        # 3. Mild self-attention
        M[i, i] += 0.1

        # 4. Same-string repetition: attend to most recent identical token
        for j in range(i - 1, -1, -1):
            if clean[j] == clean[i] and clean[i] not in ("", ","):
                M[i, j] += 0.2
                break

        # 5. Function words / infinitival "to" attend to the nearest preceding verb
        if clean[i] in func_words or pos[i] in ("PART", "ADP"):
            for j in range(i - 1, -1, -1):
                if pos[j] in ("VERB", "AUX"):
                    M[i, j] += 0.6
                    break

        # 6. Sentence-initial subjects / pronouns / determiners attend to last period
        if pos[i] in ("PRON", "PROPN", "DET") or tokens[i].startswith("\u0120") and tokens[i][1:2].isupper():
            for j in range(i - 1, -1, -1):
                if clean[j] in (".", "!", "?"):
                    M[i, j] += 0.3
                    break

        # 7. Day/night/time words attend to their preceding determiner or time word
        if clean[i] in ("day", "night") and i >= 1:
            for j in range(i - 1, -1, -1):
                if clean[j] in ("one", "all", "every"):
                    M[i, j] += 0.5
                    break

        # 8. Content words: weaken the first-token sink and redirect that mass
        #    to the nearest preceding clause boundary (comma / sentence end).
        if (i > 0 and pos[i] in ("NOUN", "VERB", "ADJ", "ADV", "PROPN")
                and clean[i] not in func_words):
            M[i, 0] -= 0.25
            for j in range(i - 1, -1, -1):
                if clean[j] in boundary_words:
                    M[i, j] += 0.25
                    break

    M = apply_causal_mask(M)
    M = make_row_stochastic(M)
    return tokens, M
