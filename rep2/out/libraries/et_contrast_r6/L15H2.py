def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    if n == 0:
        return tokens, np.zeros((0, 0))

    clean = [t.lstrip("\u2581") for t in tokens]
    is_word = [c[:1].isalpha() for c in clean]

    # Coarse spaCy POS per model token (via character alignment).
    doc = spacy_parse(sentence)
    aligned = align_tokens_to_spacy(sentence, tokens, tokenizer)
    pos = [doc[sids[0]].pos_ if sids else "X" for sids in aligned]
    content = [p in ("NOUN", "PROPN") for p in pos]

    M = np.zeros((n, n), dtype=np.float64)
    M[0, 0] = 1.0

    for i in range(1, n):
        # 1. Attention sink on the first token (roughly constant share, slightly varying).
        M[i, 0] += 0.7

        # 2. Weak previous-token attention.
        M[i, i - 1] += 0.08

        # 3. Governing content word: auxiliaries attend strongly to the nearest
        #    preceding noun (their subject); prepositions/determiners more weakly.
        if pos[i] in ("AUX", "ADP", "DET", "PART"):
            w = {"AUX": 0.5, "ADP": 0.12}.get(pos[i], 0.05)
            for j in range(i - 1, max(-1, i - 4), -1):
                if content[j]:
                    M[i, j] += w
                    break

        # 4. Content words partly attend to themselves.
        if content[i]:
            M[i, i] += 0.08

        # 5. Repetition: only the most recent earlier occurrence of the same word.
        if is_word[i]:
            for j in range(i - 1, -1, -1):
                if clean[j] == clean[i]:
                    M[i, j] += 0.06
                    break

    # 6. Retrieval of the entity bound to a repeated query: find the last position L
    #    whose (token, next token) bigram occurred earlier; earlier occurrences of that
    #    bigram point to their governing content word, which is retrieved by later rows.
    L = None
    for i in range(n - 2, 0, -1):
        if any(clean[p] == clean[i] and clean[p + 1] == clean[i + 1] for p in range(i)):
            L = i
            break
    if L is not None:
        targets = [p for p in range(L) if clean[p] == clean[L] and clean[p + 1] == clean[L + 1]]
        for i in range(L + 1, n):
            M[i, L] += 0.1
            for p in targets:
                M[i, p] += 0.08
                for j in range(p - 1, max(-1, p - 7), -1):
                    if content[j]:
                        M[i, j] += 0.15
                        break

    M = apply_causal_mask(M)
    M = make_row_stochastic(M)
    return tokens, M
