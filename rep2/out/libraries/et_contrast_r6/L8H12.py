def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    if n == 0:
        return tokens, np.zeros((0, 0))

    # Normalize SentencePiece markers / case for lexical comparison
    norm = [t.replace("\u2581", "").lower() for t in tokens]

    # Part-of-speech of each model token via spaCy alignment
    doc = spacy_parse(sentence)
    aligned = align_tokens_to_spacy(sentence, tokens, tokenizer)
    pos = []
    for idxs in aligned:
        pos.append(doc[idxs[0]].pos_ if idxs else "X")

    # Nominal tokens (nouns / proper nouns) are the ones that copy earlier occurrences
    nominal = [p in ("NOUN", "PROPN") and norm[k] != "" for k, p in enumerate(pos)]

    raw = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        # Dominant self-attention
        raw[i, i] = 1.0
        if i > 0:
            # Attention sink on BOS: very strong at position 1, decaying quickly,
            # with a small constant floor elsewhere
            raw[i, 0] += 0.05 + 4.5 * np.exp(-2.1 * (i - 1))

        if nominal[i]:
            # Earlier occurrences of the same nominal token share a modest, uniform weight
            matches = [j for j in range(i) if nominal[j] and norm[j] == norm[i]]
            for j in matches:
                raw[i, j] += 0.4 / len(matches)

            # Induction-style copy: a repeated nominal preceded by a matching nominal
            # (e.g. "X Y ... X Y") attends strongly to the earlier occurrence
            if i > 0 and nominal[i - 1]:
                for j in matches:
                    if j > 0 and nominal[j - 1] and norm[j - 1] == norm[i - 1]:
                        raw[i, j] += 3.0

    raw = apply_causal_mask(raw)
    return tokens, make_row_stochastic(raw)
