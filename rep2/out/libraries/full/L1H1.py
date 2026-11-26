def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    punct_chars = set(".,!?\"")

    def is_punct(t):
        return any(c in punct_chars for c in t)

    def is_boundary(t):
        return any(c in ".!?" for c in t)

    M = np.zeros((n, n), dtype=np.float64)
    last_punct = -1
    last_boundary = -1
    for i in range(n):
        row = np.zeros(i + 1)
        # Small uniform baseline over causal context
        row[: i + 1] += 0.01
        # First-token sink, strongest for the first few positions
        sink = 0.8 if i <= 3 else 0.15
        row[0] += sink
        # NEW: early punctuation leans further toward the first token
        if is_punct(tokens[i]) and i <= 5:
            row[0] += 0.3
        # Self attention (NEW: stronger on sentence-ending punctuation)
        row[i] += 0.45 if is_boundary(tokens[i]) else 0.25
        # Previous-token attention
        if i >= 1:
            row[i - 1] += 0.35
        # Attend to most recent punctuation mark (clause/sentence boundary)
        if last_punct >= 0 and last_punct < i:
            w = 0.5
            if i >= 1 and is_boundary(tokens[i - 1]):
                w = 0.8
            # NEW: commas are over-attended; weaken when the last mark is a comma
            if not is_boundary(tokens[last_punct]):
                w = 0.2 if w == 0.5 else 0.4
            row[last_punct] += w
        # Punctuation tokens attend to previous boundary token
        # NEW: skip this bonus for boundary-after-boundary (over-predicted)
        if is_punct(tokens[i]) and last_punct >= 0 and last_punct < i:
            if not (is_boundary(tokens[i]) and is_boundary(tokens[last_punct])):
                row[last_punct] += 0.3
        # NEW: non-punctuation tokens in a sentence attend to its opening boundary
        if (not is_punct(tokens[i])) and last_boundary >= 0 and last_boundary < i - 1:
            row[last_boundary] += 0.25
        M[i, : i + 1] = row
        if is_punct(tokens[i]):
            last_punct = i
        if is_boundary(tokens[i]):
            last_boundary = i

    M = apply_causal_mask(M)
    M = make_row_stochastic(M)
    return tokens, M
