def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    M = np.zeros((n, n), dtype=np.float64)

    # Sentence-boundary tokens (ending in . ! ?) after stripping BPE space marker
    is_boundary = [t.replace("\u0120", "").endswith((".", "!", "?")) for t in tokens]

    # NEW: sentence-start tokens (first token overall, or first token after a boundary)
    is_sent_start = [i == 0 or is_boundary[i - 1] for i in range(n)]

    last_boundary = -1
    cur_sent_start = 0
    for i in range(n):
        if is_sent_start[i]:
            cur_sent_start = i

        # Self-attention; boundary tokens attend to themselves more strongly
        M[i, i] += 0.4 if is_boundary[i] else 0.3

        # First-token sink
        M[i, 0] += 0.3

        # Most recent earlier sentence boundary
        if last_boundary >= 0 and last_boundary != i:
            M[i, last_boundary] += 0.4

        # Weak previous-token and diffuse causal background
        if i > 0:
            M[i, i - 1] += 0.05
        M[i, : i + 1] += 0.02

        # NEW: tokens within a sentence attend to that sentence's opening token
        if cur_sent_start < i:
            M[i, cur_sent_start] += 0.25

        # NEW: the opening sentence leans further on the first-token sink
        if last_boundary < 0 and i > 0:
            M[i, 0] += 0.3

        if is_boundary[i]:
            last_boundary = i

    M = apply_causal_mask(M)
    M = make_row_stochastic(M)
    return tokens, M
