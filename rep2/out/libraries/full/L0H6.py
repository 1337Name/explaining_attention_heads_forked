def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    if n == 0:
        return tokens, np.zeros((0, 0))

    # Part-of-speech tag per model token (via spaCy alignment)
    doc = spacy_parse(sentence)
    aligned = align_tokens_to_spacy(sentence, tokens, tokenizer)
    pos = []
    for sids in aligned:
        pos.append(doc[sids[0]].pos_ if sids else "X")

    scores = np.full((n, n), 0.01)

    for i in range(n):
        # First-token sink: strongest for early positions, weaker later
        scores[i, 0] += 0.35 if i < 6 else 0.15

        # Self-attention
        scores[i, i] += 0.4

        # Previous-token bias
        if i >= 1:
            scores[i, i - 1] += 0.1

        # Attention to earlier tokens that are embedding-similar (repeated/related words)
        for j in range(i):
            sim = embedding_similarity(tokens, i, j, tokenizer)
            if sim > 0.4:
                scores[i, j] += 0.5 * sim

        # Function words / modifiers / pronouns attend to the most recent noun head
        if pos[i] in ("DET", "ADJ", "PRON", "ADP", "PART", "AUX"):
            for j in range(i - 1, -1, -1):
                if pos[j] in ("NOUN", "PROPN"):
                    scores[i, j] += 0.3
                    break

        # Nouns attend to the most recent preceding adjective/determiner
        if pos[i] in ("NOUN", "PROPN"):
            for j in range(i - 1, -1, -1):
                if pos[j] in ("ADJ", "DET"):
                    scores[i, j] += 0.1
                    break

        # --- Added special-case handlers ---

        # (a) Sink persistence: the real first-token sink stays strong through the
        #     whole sentence, so add a modest boost for later positions only.
        if i >= 6:
            scores[i, 0] += 0.15

        # (b) Content words (verbs, conjunctions, other non-function tokens) that
        #     are not already covered by the function-word rule recall the most
        #     recent noun head, as observed in the real attention.
        if pos[i] not in ("DET", "ADJ", "PRON", "ADP", "PART", "AUX", "NOUN", "PROPN") and i >= 1:
            for j in range(i - 1, -1, -1):
                if pos[j] in ("NOUN", "PROPN"):
                    scores[i, j] += 0.2
                    break

    scores = apply_causal_mask(scores)
    attn = make_row_stochastic(scores)
    return tokens, attn
