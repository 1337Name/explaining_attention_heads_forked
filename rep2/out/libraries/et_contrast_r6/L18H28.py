def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    M = np.zeros((n, n), dtype=np.float64)

    # Coarse linguistic class per model token, from spaCy via alignment.
    try:
        doc = spacy_parse(sentence)
        aligned = align_tokens_to_spacy(sentence, tokens, tokenizer)
        pos = []
        for sids in aligned:
            pos.append(doc[sids[0]].pos_ if sids else "X")
    except Exception:
        pos = ["X"] * n

    CONTENT = {"NOUN", "PROPN", "VERB", "ADJ", "NUM"}

    def surface(t):
        return t.lstrip("\u2581").lower()

    def is_punct(t):
        s = t.lstrip("\u2581")
        return len(s) > 0 and all(not c.isalnum() for c in s)

    content = [pos[k] in CONTENT for k in range(n)]
    punct = [is_punct(tokens[k]) for k in range(n)]

    for i in range(n):
        # 1) Attention sink on BOS, weaker than a flat sink would be.
        M[i, 0] += 0.50

        # 2) Weak local term on the previous token.
        if i >= 1:
            M[i, i - 1] += 0.10

        # 3) Diffuse spread over the whole prefix.
        M[i, : i + 1] += 0.10 / (i + 1)

        # 4) Content-word retrieval: function words and punctuation look back
        #    to earlier content words, weighted by recency and split evenly.
        cand = [j for j in range(1, i) if content[j]]
        if cand and not content[i]:
            w = np.array([1.0 + (j / max(i, 1)) for j in cand])
            w = w / w.sum()
            for j, wj in zip(cand, w):
                M[i, j] += 0.20 * wj

        # 5) Repetition: a token attends to earlier identical surface forms,
        #    and punctuation to earlier punctuation of the same kind.
        same = [j for j in range(1, i) if surface(tokens[j]) == surface(tokens[i])]
        if same:
            for j in same:
                M[i, j] += 0.10 / len(same)
        if punct[i]:
            pj = [j for j in range(1, i) if punct[j] and tokens[j] == tokens[i]]
            for j in pj:
                M[i, j] += 0.10 / max(len(pj), 1)

    M = apply_causal_mask(M)
    return tokens, make_row_stochastic(M)
