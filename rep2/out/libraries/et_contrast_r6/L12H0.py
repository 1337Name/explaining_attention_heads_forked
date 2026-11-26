def predict_attention_map(sentence: str, tokenizer):
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    S = np.zeros((n, n), dtype=np.float64)
    if n == 0:
        return tokens, S
    S[0, 0] = 1.0

    norm = [t.replace("\u2581", "").lower() for t in tokens]

    # Coarse part-of-speech per model token (via spaCy alignment)
    doc = spacy_parse(sentence)
    align = align_tokens_to_spacy(sentence, tokens, tokenizer)
    pos = []
    for idxs in align:
        pos.append(doc[idxs[0]].pos_ if idxs else "X")

    # Embedding similarity between token types
    emb = _get_embeddings()
    ids = []
    for t in tokens:
        try:
            ids.append(tokenizer.convert_tokens_to_ids(t))
        except Exception:
            ids.append(0)
    E = emb[np.asarray(ids)]
    E = E / np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-9)
    sim = E @ E.T

    # Classes (general, from spaCy POS)
    content_pos = {"AUX", "ADP", "PROPN", "NOUN", "VERB", "ADV", "ADJ", "NUM"}
    nominal_pos = {"PROPN", "NOUN", "NUM", "ADJ"}
    relational_pos = {"AUX", "ADP", "VERB"}

    for i in range(1, n):
        reps = [j for j in range(1, i) if norm[j] and norm[j] == norm[i]]
        is_content = pos[i] in content_pos

        # Sink: function-like tokens keep a high sink; a repeat of a content
        # token lowers it by a fixed, non-accumulating amount.
        sink = 0.90 if not is_content else 0.80
        if reps and is_content:
            sink -= 0.10
        sink = max(0.55, sink)
        S[i, 0] = sink

        raw = np.zeros(i + 1)

        # Exact earlier occurrence: strongest, mild recency preference
        for j in reps:
            raw[j] += 1.0 + 0.5 * (j / i)

        # Previous token: relational words (aux/adp/verb) look back to the
        # nominal they attach to; other tokens use a weak local bias.
        if i - 1 >= 1:
            if pos[i] in relational_pos and pos[i - 1] in nominal_pos:
                raw[i - 1] += 0.5
            else:
                raw[i - 1] += 0.1

        # Nearest earlier token of the same syntactic role (only the most
        # recent one, not a diffuse spread over all of them).
        if pos[i] in relational_pos:
            for j in range(i - 1, 0, -1):
                if pos[j] == pos[i] and j not in reps:
                    raw[j] += 0.15
                    break

        # Embedding-related token types
        for j in range(1, i):
            if j not in reps and norm[j] and sim[i, j] > 0.5:
                raw[j] += 0.3 * sim[i, j]

        # Small self weight
        raw[i] += 0.05

        total = raw.sum()
        if total > 0:
            S[i, : i + 1] += (1.0 - sink) * raw / total
        else:
            S[i, : i + 1] += (1.0 - sink) / (i + 1)

    S = apply_causal_mask(S)
    S = make_row_stochastic(S)
    return tokens, S
