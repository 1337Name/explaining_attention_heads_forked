def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    if n == 0:
        return tokens, np.zeros((0, 0))

    norm = [t.replace("\u0120", "").replace("##", "").lower() for t in tokens]
    M = np.zeros((n, n), dtype=np.float64)

    # Special-case handler: for non-initial queries the head behaves as a
    # near-hard attention sink on the first token. In that regime the
    # repeated-surface and embedding-similarity terms are largely absent from
    # the real attention, so they are damped. Row 0 and all other weights are
    # left exactly as in the original.
    SINK_BOOST = 4.0
    DAMP = 0.1

    for i in range(n):
        logits = np.full(i + 1, -1e9)
        sink_regime = i > 0
        scale = DAMP if sink_regime else 1.0
        for j in range(i + 1):
            s = 0.0
            # Attention-sink behaviour: strong bias toward the first token
            if j == 0:
                s += 5.0
                if sink_regime:
                    s += SINK_BOOST
            # Self-attention
            if j == i:
                s += 1.0
            # Repeated surface form (same word earlier in the text)
            if j < i and norm[j] == norm[i] and norm[i] != "":
                s += 2.5 * scale
            # Semantic / morphological relatives in embedding space
            if j < i and j != 0:
                sim = embedding_similarity(tokens, i, j, tokenizer)
                s += 2.0 * max(0.0, sim) * scale
            # Slight recency bias for the immediately preceding token
            if j == i - 1:
                s += 0.3
            logits[j] = s
        logits = logits - logits.max()
        w = np.exp(logits)
        M[i, : i + 1] = w / w.sum()

    M = apply_causal_mask(M)
    M = make_row_stochastic(M)
    return tokens, M
