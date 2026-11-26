def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    # Heuristic model of L11H10: a strong attention sink on the first token,
    # self/previous-token attention, attention to repeated or embedding-similar
    # earlier tokens, and a mild pull toward earlier verbs for later
    # pronouns/nouns/adverbs.
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    if n == 0:
        return tokens, np.zeros((0, 0))

    # Coarse part-of-speech per model token via spaCy alignment
    try:
        fwd = align_tokens_to_spacy(sentence, tokens, tokenizer)
        doc = spacy_parse(sentence)
        pos = []
        for sids in fwd:
            pos.append(doc[sids[0]].pos_ if sids else "X")
    except Exception:
        pos = ["X"] * n

    clean = [t.lstrip("\u0120").lstrip("#").lower() for t in tokens]

    M = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(i + 1):
            score = 0.02
            # Attention sink on first token
            if j == 0:
                score += 2.0
            # Self and previous-token attention
            if j == i:
                score += 0.8
            elif j == i - 1:
                score += 0.3
            # Recency decay
            score += 0.1 * np.exp(-(i - j) / 8.0)
            # Repeated words / embedding-similar earlier tokens
            if j != i:
                if clean[j] and clean[j] == clean[i]:
                    score += 1.0
                else:
                    sim = embedding_similarity(tokens, i, j, tokenizer)
                    if sim > 0.5:
                        score += 0.3 * sim
            # Later non-verbs pull toward earlier verbs
            if pos[j] == "VERB" and pos[i] in ("PRON", "NOUN", "ADV", "ADJ"):
                score += 0.5
            # Punctuation attends to earlier punctuation
            if pos[i] == "PUNCT" and pos[j] == "PUNCT" and j != i:
                score += 0.3
            M[i, j] = score

    # ---- Special-case handler (added) ----
    # 1) The first-token sink strengthens as context accumulates: real attention
    #    to token 0 rises well above the original's fixed value in later positions.
    # 2) Repeated-word links to earlier copies are overpredicted; damp them.
    # 3) Function words (determiners, adjectives, prepositions, conjunctions,
    #    auxiliaries) look back to the nearest content word (noun/verb) within a
    #    short window, e.g. "the" -> "necklace", "and" -> "shiny".
    FUNC_POS = ("DET", "ADJ", "ADP", "CCONJ", "PART", "AUX", "ADV")
    CONTENT_POS = ("NOUN", "PROPN", "VERB")
    for i in range(n):
        if i >= 1:
            M[i, 0] += 1.5 * i / (i + 6.0)
        for j in range(i):
            if clean[j] and clean[j] == clean[i]:
                M[i, j] *= 0.3
        if i >= 1 and pos[i] in FUNC_POS:
            for j in range(i - 1, max(-1, i - 7), -1):
                if pos[j] in CONTENT_POS:
                    M[i, j] += 0.8
                    break

    M = apply_causal_mask(M)
    M = make_row_stochastic(M)
    return tokens, M
