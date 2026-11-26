def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    punct = set(list('.,!?"\'') + ['."', '!"', '?"', ',"'])
    speech = {"said", "asked", "says", "replied", "told", "say", "ask"}

    clean = [t.lstrip("\u0120").lstrip("##") for t in tokens]
    raw = np.zeros((n, n), dtype=np.float64)

    for i in range(n):
        for j in range(i + 1):
            score = 0.0
            # attention-sink-like behaviour toward the first token
            if j == 0:
                score += 2.0
            # self-attention
            if j == i:
                score += 1.5
            # same surface token earlier in the sentence (repeats)
            if j < i and clean[j] == clean[i] and clean[i] != "":
                score += 1.5
            # punctuation / clause boundaries as keys
            if clean[j] in punct or clean[j] in (".", ",", '"', "!", "?"):
                score += 0.8
            # speech verbs as keys
            if clean[j].lower() in speech:
                score += 0.8
            # mild local recency bias
            score += 0.5 * np.exp(-(i - j) / 8.0)

            # Special case: for non-initial queries, the first token acts as a
            # strong attention sink (real attention ~0.5-0.9, mostly missed).
            # Fires only for (i > 0, j == 0); all other weights are unchanged.
            if i > 0 and j == 0:
                score += 2.0

            raw[i, j] = np.exp(score)

    mat = apply_causal_mask(raw)
    mat = make_row_stochastic(mat)
    return tokens, mat
