def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    if n == 0:
        return tokens, np.zeros((0, 0))

    delimiters = {".", ",", "Ċ", "!", "?", "ĊĊ"}
    scores = np.zeros((n, n), dtype=np.float64)

    def is_punct(tok):
        s = tok.replace("Ġ", "").replace("Ċ", "").strip()
        return len(s) > 0 and not any(c.isalnum() for c in s)

    for i in range(n):
        # Special case: second token is a full self-attention row
        if i == 1:
            scores[1, 1] = 1.0
            continue

        # Weak uniform background over the causal window
        scores[i, : i + 1] += 0.01

        # Attention sink on the first token: largely absent for this head
        sink_w = 0.25 if i < 2 else 0.05
        scores[i, 0] += sink_w
        if i >= 1:
            scores[i, 1] += 0.10

        # Previous-token bias; weakened for a content word right after punctuation
        prev_w = 0.15
        if i >= 1 and is_punct(tokens[i - 1]) and not is_punct(tokens[i]):
            prev_w = 0.05
        if i >= 1:
            scores[i, i - 1] += prev_w

        # Self-attention, modest; punctuation/quote tokens self-attend strongly
        scores[i, i] += 0.08
        if is_punct(tokens[i]):
            scores[i, i] += 0.50

        for j in range(i + 1):
            # Attend to sentence delimiters, with recency decay
            if tokens[j] in delimiters and j != i:
                decay = 1.0 / (1.0 + 0.05 * (i - j))
                scores[i, j] += 0.10 * decay

            # Repeated surface token
            if j != i and tokens[j] == tokens[i] and tokens[i] not in delimiters:
                scores[i, j] += 0.30

        # Current token attends to the most recent delimiter (sentence-level anchor)
        last_delim = None
        for j in range(i, -1, -1):
            if tokens[j] in delimiters and j != i:
                last_delim = j
                break
        if last_delim is not None:
            scores[i, last_delim] += 0.08

    scores = apply_causal_mask(scores)
    attn = make_row_stochastic(scores)
    return tokens, attn
