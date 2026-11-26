def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    if n == 0:
        return tokens, np.zeros((0, 0))

    doc = spacy_parse(sentence)
    fwd = align_tokens_to_spacy(sentence, tokens, tokenizer)

    pos = [""] * n
    lem = [""] * n
    for i in range(n):
        if fwd[i]:
            w = doc[fwd[i][0]]
            pos[i] = w.pos_
            lem[i] = w.lemma_.lower()
        else:
            lem[i] = tokens[i].lstrip("\u0120").lower()

    M = np.zeros((n, n), dtype=np.float64)
    last_noun = None

    for i in range(n):
        # Attention sink on the first token (stronger near the start)
        M[i, 0] += 0.3 if i <= 4 else 0.1
        # NEW: real heads keep a persistent sink on the first token for
        # later positions; add a boost only beyond the early window
        if i > 4:
            M[i, 0] += 0.25
        # Self attention (unchanged)
        M[i, i] += 0.3
        # Previous-token attention; stronger for word-internal subword pieces
        if i > 0:
            is_cont = not tokens[i].startswith("\u0120")
            M[i, i - 1] += 0.3 if is_cont else 0.1

        # Pronouns / determiners / adjectives reference the latest noun
        if pos[i] in ("PRON", "DET", "ADJ", "NUM") and last_noun is not None:
            M[i, last_noun] += 0.6

        # NEW: verbs and adverbs tend to look back at the most recent noun
        # (e.g. "cut" -> "tree", "play" -> "game")
        if pos[i] in ("VERB", "ADV") and last_noun is not None and last_noun != i:
            M[i, last_noun] += 0.2

        # Nouns: attend to a previous occurrence of the same lemma
        if pos[i] in ("NOUN", "PROPN"):
            prev_same = [j for j in range(i) if lem[j] == lem[i] and lem[j] != ""]
            if prev_same:
                M[i, prev_same[-1]] += 0.5
            elif last_noun is not None:
                M[i, last_noun] += 0.15

        # Repeated / semantically related tokens elsewhere
        for j in range(i):
            if lem[j] and lem[j] == lem[i] and j != i:
                M[i, j] += 0.15
            elif j > 0 and i - j <= 40:
                sim = embedding_similarity(tokens, i, j, tokenizer)
                if sim > 0.5:
                    M[i, j] += 0.2 * sim

        if pos[i] in ("NOUN", "PROPN"):
            last_noun = i

    M = apply_causal_mask(M)
    return tokens, make_row_stochastic(M)
