def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    if n == 0:
        return tokens, np.zeros((0, 0))

    sent_end = {".", "!", "?"}
    is_boundary = [t.lstrip("\u0120") in sent_end for t in tokens]
    is_comma = [t.lstrip("\u0120") == "," for t in tokens]
    is_subword = [
        (i > 0 and not t.startswith("\u0120") and t.isalnum())
        for i, t in enumerate(tokens)
    ]

    m = np.zeros((n, n), dtype=np.float64)
    last_boundary = -1
    for i in range(n):
        row = np.zeros(n, dtype=np.float64)

        # attention sink on first token, plus self-attention
        row[0] += 3.0
        row[i] += 1.0

        # most recent sentence boundary strictly before i (sentence-level head)
        if last_boundary >= 0:
            row[last_boundary] += 1.0

        # boundary tokens attend to themselves more strongly
        if is_boundary[i]:
            row[i] += 1.0

        # commas: weak attention to the most recent comma
        last_comma = max((j for j in range(i) if is_comma[j]), default=-1)
        if last_comma >= 0:
            row[last_comma] += 0.4

        # subword continuations lean on the first token
        if is_subword[i]:
            row[0] += 1.5

        # weak recency bias
        if i > 0:
            row[i - 1] += 0.5

        # small uniform floor over the causal prefix
        row[: i + 1] += 0.05

        m[i] = row
        if is_boundary[i]:
            last_boundary = i

    m = apply_causal_mask(m)
    m = make_row_stochastic(m)
    return tokens, m
