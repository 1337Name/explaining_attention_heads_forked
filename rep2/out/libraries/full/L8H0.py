def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    if n == 0:
        return tokens, np.zeros((0, 0))

    boundary_marks = {".", "!", "?"}
    M = np.zeros((n, n), dtype=np.float64)

    for i in range(n):
        row = np.zeros(n, dtype=np.float64)

        # Strong attention sink on the first token (observed for "Once")
        row[0] += 0.30

        # Special case: for non-initial tokens, the real head sends most of its
        # mass to the first-token sink (~0.8-0.9), far more than the base 0.30.
        # Add an extra sink boost only for these rows; row 0 is unaffected.
        if i > 0:
            row[0] += 2.0

        # Self-attention on the current token (repeated words, "she"->"she", etc.)
        row[i] += 0.20

        # Weak attention to the immediately preceding token
        if i > 0:
            row[i - 1] += 0.10

        # Attend to the most recent sentence boundary ('.', '!', '?'),
        # which is the dominant syntactic/discourse anchor in the examples
        last_boundary = None
        for j in range(i - 1, -1, -1):
            if tokens[j].lstrip("\u0120") in boundary_marks:
                last_boundary = j
                break
        if last_boundary is not None:
            row[last_boundary] += 0.20

        # Diffuse causal background attention
        row[: i + 1] += 0.20 / (i + 1)

        M[i] = row

    M = apply_causal_mask(M)
    M = make_row_stochastic(M)
    return tokens, M
