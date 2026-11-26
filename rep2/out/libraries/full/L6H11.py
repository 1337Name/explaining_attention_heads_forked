def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    if n == 0:
        return tokens, np.zeros((0, 0))

    # Linguistic features: POS per model token via spaCy alignment
    doc = _get_nlp()(sentence)
    align = align_tokens_to_spacy(sentence, tokens, tokenizer)
    pos = []
    for sids in align:
        if sids:
            pos.append(doc[sids[0]].pos_)
        else:
            pos.append("X")

    words = [t.lstrip("\u0120").lower() for t in tokens]
    pronouns = {"it", "he", "she", "they", "its", "him", "her", "them", "his", "their"}
    content_pos = {"NOUN", "PROPN", "VERB"}
    sent_end = {".", "!", "?"}

    M = np.zeros((n, n), dtype=np.float64)

    for i in range(n):
        # Self and previous-token positional bias
        M[i, i] += 0.25
        if i > 0:
            M[i, i - 1] += 0.20

        # First-token sink, stronger at sentence starts / after punctuation
        sentence_start = (i > 0 and tokens[i - 1] in
                          ("." , "\u0120.", "!", "?", "\u010a")) or i == 1
        M[i, 0] += 0.35 if sentence_start else 0.12
        if words[i] in ("but", "now", "suddenly", "then") or tokens[i] in sent_end:
            M[i, 0] += 0.25

        # Pronouns / function words attend to nearest preceding content word
        if words[i] in pronouns or pos[i] in ("PRON", "DET"):
            for j in range(i - 1, -1, -1):
                if pos[j] in content_pos:
                    M[i, j] += 0.35
                    break

        # Verb-like / clause-internal words attend to recent content words
        if pos[i] in ("ADP", "PART", "AUX") and i > 0:
            for j in range(i - 1, -1, -1):
                if pos[j] in content_pos:
                    M[i, j] += 0.15
                    break

        # Repetition / lexical relatives attend to earlier occurrences
        for j in range(i):
            if j != i and words[j] == words[i] and words[i]:
                M[i, j] += 0.30
            elif j != i and words[i] and words[j]:
                sim = embedding_similarity(tokens, i, j, tokenizer)
                if sim > 0.6:
                    M[i, j] += 0.10

        # Weak diffuse baseline over previous tokens
        M[i, : i + 1] += 0.02

        # --- Special case: first-token sink for generic tokens ---
        # Real head sends most attention from ordinary content/punctuation
        # tokens to the first token, and little to self. Fires only for
        # tokens not handled by the pronoun / function-word branches.
        pattern_fired = (words[i] in pronouns
                         or pos[i] in ("PRON", "DET", "ADP", "PART", "AUX"))
        if i >= 2 and not pattern_fired:
            M[i, 0] += 1.0
            M[i, i] *= 0.5

    M = apply_causal_mask(M)
    return tokens, make_row_stochastic(M)
