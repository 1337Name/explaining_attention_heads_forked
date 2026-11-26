def predict_attention_map(sentence: str, tokenizer):
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    M = np.zeros((n, n), dtype=np.float64)

    # Linguistic features via spaCy alignment (fallback: no POS info)
    pos = [None] * n
    try:
        doc = spacy_parse(sentence)
        al = align_tokens_to_spacy(sentence, tokens, tokenizer)
        for i, sids in enumerate(al):
            if sids:
                pos[i] = doc[sids[0]].pos_
    except Exception:
        pass

    clean = [t.lstrip("\u0120").lower() for t in tokens]
    nominal = {"NOUN", "PROPN"}
    content = {"NOUN", "PROPN", "VERB", "ADJ", "ADV"}
    pronouns = {"it", "he", "she", "her", "his", "him", "its", "they", "them", "their"}

    for i in range(n):
        # Attention sink on first token (dominant in examples)
        M[i, 0] += 0.9
        # Self and previous-token components
        M[i, i] += 0.4
        if i >= 1:
            M[i, i - 1] += 0.3

        # Repeated content word: attend to most recent identical token
        if clean[i] and pos[i] in content:
            for j in range(i - 1, -1, -1):
                if clean[j] == clean[i]:
                    M[i, j] += 1.0
                    break
            else:
                # Semantically close content word via embedding similarity
                best, best_j = 0.0, None
                for j in range(i - 1, -1, -1):
                    if pos[j] in content and clean[j] != clean[i]:
                        s = embedding_similarity(tokens, i, j, tokenizer)
                        if s > best:
                            best, best_j = s, j
                if best_j is not None and best > 0.5:
                    M[i, best_j] += 0.6 * best

        # Pronouns / determiners: attend to most recent noun antecedent
        if clean[i] in pronouns or pos[i] in ("PRON", "DET"):
            for j in range(i - 1, -1, -1):
                if pos[j] in nominal:
                    M[i, j] += 0.8
                    break

        # Modest pull toward the most recent noun for other content tokens
        if pos[i] in content:
            for j in range(i - 1, -1, -1):
                if pos[j] in nominal:
                    M[i, j] += 0.2
                    break

    # ---- Special-case handler: sink vs. local attention by word class ----
    func_pos = {"ADP", "CCONJ", "SCONJ", "AUX", "PART", "PUNCT"}
    sink_pos = {"DET", "NOUN", "PROPN", "VERB", "ADJ", "ADV", "PRON"}
    for i in range(1, n):
        if pos[i] in func_pos:
            # Function words/punctuation: shift sink mass to the previous token
            moved = min(M[i, 0], 0.5)
            M[i, 0] -= moved
            M[i, i - 1] += moved
        elif pos[i] in sink_pos:
            # Content words and determiners: stronger pull to the sink
            M[i, 0] += 0.5

        # Repeated content word: copying is much weaker than the base rule
        if clean[i] and pos[i] in content:
            for j in range(i - 1, -1, -1):
                if clean[j] == clean[i]:
                    M[i, j] = max(M[i, j] - 0.8, 0.0)
                    break

    M = apply_causal_mask(M)
    M = make_row_stochastic(M)
    return tokens, M
