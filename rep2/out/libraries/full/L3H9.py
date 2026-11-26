def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    if n == 0:
        return tokens, np.zeros((0, 0))

    # Mark tokens that begin a new sentence/clause (after . ! ? or newline).
    def is_boundary(tok):
        t = tok.replace("\u0120", " ").strip()
        return t in (".", "!", "?") or tok.endswith(("\u010a", "\u010a\u010a")) or t.endswith((".", "!", "?"))

    def is_punct(tok):
        t = tok.replace("\u0120", " ").strip()
        return len(t) == 0 or not any(ch.isalnum() for ch in t)

    boundary_starts = [i for i in range(n) if i > 0 and is_boundary(tokens[i - 1])]

    M = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        # Self-attention
        M[i, i] += 0.30
        # First-token (attention sink) attention
        M[i, 0] += 0.25
        # Previous-token attention
        if i > 0:
            M[i, i - 1] += 0.15
        # Most recent sentence-initial token before i
        starts = [s for s in boundary_starts if s <= i]
        if starts:
            M[i, starts[-1]] += 0.15
        # Earlier occurrences of the same token (repeat / copy-like)
        same = [j for j in range(i) if tokens[j] == tokens[i]]
        if same:
            for j in same:
                M[i, j] += 0.10 / len(same)
        # Weak content-driven component: attend to recent earlier
        # tokens with high embedding similarity
        if i > 0:
            sims = np.array([max(embedding_similarity(tokens, i, j, tokenizer), 0.0)
                             for j in range(i)])
            if sims.sum() > 0:
                M[i, :i] += 0.10 * sims / sims.sum()
        # Small uniform causal background
        M[i, : i + 1] += 0.05 / (i + 1)

    # Special-case handler: mid-sentence content tokens (not sentence-initial,
    # not punctuation) are dominated by the sink token and the previous token,
    # with weak self-attention. Only these rows are adjusted.
    for i in range(1, n):
        if i in boundary_starts or is_punct(tokens[i]):
            continue
        row = M[i, : i + 1].copy()
        s = row.sum()
        if s <= 0:
            continue
        row /= s
        target = np.zeros(i + 1)
        target[0] += 0.55
        target[i - 1] += 0.25
        target[i] += 0.05
        target /= target.sum()
        alpha = 0.6  # keep 60% of the original structure
        M[i, : i + 1] = alpha * row + (1 - alpha) * target

    M = apply_causal_mask(M)
    M = make_row_stochastic(M)
    return tokens, M
