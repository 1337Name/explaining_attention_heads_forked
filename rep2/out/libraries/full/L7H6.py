def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    if n == 0:
        return tokens, np.zeros((0, 0))

    # Linguistic features via spaCy alignment
    aligned = align_tokens_to_spacy(sentence, tokens, tokenizer)
    doc = _get_nlp()(sentence)
    pos = []
    for sids in aligned:
        if sids:
            pos.append(doc[sids[0]].pos_)
        else:
            pos.append("X")

    clean = [t.lstrip("\u0120").lstrip("##").strip() for t in tokens]
    is_punct = [c in {".", "!", "?"} for c in clean]
    is_det = [pos[i] in ("DET", "PRON") or clean[i].lower() in ("the", "a", "an", "its", "his", "her")
              for i in range(n)]
    is_mod = [pos[i] in ("ADJ", "ADV", "NUM") for i in range(n)]
    is_noun = [pos[i] in ("NOUN", "PROPN") for i in range(n)]

    # Regime detection (special-case handler): in longer multi-clause narrative
    # text the head is dominated by a first-token sink, and determiners/modifiers
    # do not strongly link to the nearest noun. Short inputs keep the defaults.
    narrative = n >= 8
    sink_boost = 0.5 if narrative else 0.0
    link_scale = 0.1 if narrative else 1.0

    M = np.full((n, n), 0.002)

    for i in range(n):
        # Attention sink on the first token
        M[i, 0] += 0.25
        if narrative and i > 0:
            M[i, 0] += sink_boost
        # Self and local attention
        M[i, i] += 0.12
        if i > 0:
            M[i, i - 1] += 0.04

        # Determiners and modifiers attend to nearest preceding noun
        if is_det[i] or is_mod[i]:
            for j in range(i - 1, -1, -1):
                if is_noun[j]:
                    M[i, j] += 0.3 * link_scale
                    break

        # Nouns attend to earlier related tokens (repetition / embedding similarity)
        if is_noun[i]:
            for j in range(i):
                if clean[j] == clean[i]:
                    M[i, j] += 0.2
                else:
                    sim = embedding_similarity(tokens, i, j, tokenizer)
                    if sim > 0.3:
                        M[i, j] += 0.15 * sim

        # Sentence-final punctuation attends to earlier periods and the nearest noun
        if is_punct[i]:
            for j in range(i - 1, -1, -1):
                if is_punct[j]:
                    M[i, j] += 0.15
                    break
            for j in range(i - 1, -1, -1):
                if is_noun[j]:
                    M[i, j] += 0.1
                    break

        # Verbs/other content words weakly attend to the nearest preceding noun
        if pos[i] in ("VERB", "AUX") and not is_det[i]:
            for j in range(i - 1, -1, -1):
                if is_noun[j]:
                    M[i, j] += 0.05
                    break

    M = apply_causal_mask(M)
    M = make_row_stochastic(M)
    return tokens, M
