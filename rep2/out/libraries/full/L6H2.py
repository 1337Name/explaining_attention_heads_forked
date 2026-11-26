def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    M = np.zeros((n, n), dtype=np.float64)

    is_punct = [t.lstrip("\u0120") in (".", "!", "?", ",", '"') for t in tokens]
    is_boundary = [t.lstrip("\u0120") in (".", "!", "?") for t in tokens]

    # Special-case handler: in longer passages the real head is a dominant
    # first-token sink and does not track sentence boundaries or commas.
    # Shorter inputs keep the original behavior exactly.
    long_context = n >= 8
    if long_context:
        sink_strong = 4.0      # sink weight for all positions (original: 5.0 / 1.0)
        boundary_w = 0.2       # weak boundary pull (original: 1.5)
        comma_self = 0.6       # no extra self-boost for commas (original: 1.2)
    else:
        sink_strong = None
        boundary_w = 1.5
        comma_self = 1.2

    last_boundary = -1
    for i in range(n):
        # Attention sink on the first token; stronger in the first few positions
        if long_context:
            M[i, 0] += sink_strong
        else:
            M[i, 0] += 5.0 if i <= 3 else 1.0

        # Self attention; punctuation attends to itself more strongly
        if is_punct[i]:
            if tokens[i].lstrip("\u0120") == ",":
                M[i, i] += comma_self
            else:
                M[i, i] += 1.2
        else:
            M[i, i] += 0.6

        # Local attention to the previous token
        if i > 0:
            M[i, i - 1] += 0.4

        # Attention to the most recent sentence boundary before i
        if last_boundary >= 0 and last_boundary < i:
            M[i, last_boundary] += boundary_w

        # Mild bonus to punctuation keys generally
        for j in range(i + 1):
            if is_punct[j]:
                M[i, j] += 0.15

        # Small diffuse component over the causal context
        M[i, : i + 1] += 0.02

        if is_boundary[i]:
            last_boundary = i

    M = apply_causal_mask(M)
    M = make_row_stochastic(M)
    return tokens, M
