def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    if n == 0:
        return tokens, np.zeros((0, 0))

    clean = [t.lstrip("\u0120").lower() for t in tokens]
    boundary = [c in {".", "!", "?"} for c in clean]
    punct = [c in {".", "!", "?", ",", '"'} for c in clean]
    # Sentence-initial tokens: first token, or the token right after a sentence boundary
    sent_start = [i == 0 or boundary[i - 1] for i in range(n)]

    M = np.zeros((n, n), dtype=np.float64)

    last_boundary = None
    last_start = None
    for i in range(n):
        # Attention sink on the first token (dominant in the examples)
        M[i, 0] += 0.35

        # Self-attention
        M[i, i] += 0.15

        # Previous-token bias
        if i > 0:
            M[i, i - 1] += 0.10

        # Punctuation/sentence-boundary tokens attend to previous boundary
        if punct[i] and last_boundary is not None:
            M[i, last_boundary] += 0.30 if boundary[i] else 0.12

        # Content tokens attend to the most recent boundary token
        if last_boundary is not None and not punct[i]:
            M[i, last_boundary] += 0.12

        # Sentence-initial tokens attend to earlier sentence-initial tokens
        if sent_start[i] and last_start is not None:
            M[i, last_start] += 0.15

        # Repeated words attend to their earlier occurrences
        for j in range(i):
            if clean[j] == clean[i] and clean[i] not in ("", " "):
                M[i, j] += 0.20

        # Light diffuse component over the causal prefix
        M[i, : i + 1] += 0.05 / (i + 1)

        if boundary[i]:
            last_boundary = i
        if sent_start[i]:
            last_start = i

    # --- Special case: content words stop sinking to the first token and
    # instead attend to the most recent determiner/punctuation anchor. ---
    ANCHORS = {",", ".", "!", "?", "a", "an", "the"}
    CONTENT_EXCLUDE = ANCHORS | {"and", "of", "to", "in", "on", "at", "with", "for"}
    for i in range(3, n):
        if punct[i] or clean[i] in CONTENT_EXCLUDE or clean[i] in ("", " "):
            continue
        # Most recent anchor strictly before i (excluding the sink itself)
        anchor = None
        for j in range(i - 1, 0, -1):
            if clean[j] in ANCHORS:
                anchor = j
                break
        if anchor is None:
            continue
        # Shift part of the sink mass onto the anchor
        moved = min(M[i, 0], 0.25)
        M[i, 0] -= moved
        M[i, anchor] += moved

    M = apply_causal_mask(M)
    M = make_row_stochastic(M)
    return tokens, M
