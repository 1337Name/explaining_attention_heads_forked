def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    if n == 0:
        return tokens, np.zeros((0, 0))

    punct = set(".,!?;:'\"")

    def is_punct(t):
        core = t.lstrip("\u0120").lstrip("\u010a")
        return len(core) > 0 and all(c in punct for c in core)

    def core(t):
        return t.lstrip("\u0120")

    M = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        # Small uniform background over the causal prefix
        M[i, : i + 1] += 0.01

        # --- Special-case handlers (default behavior below is unchanged) ---
        query_is_punct = is_punct(tokens[i])
        query_is_word = core(tokens[i]).isalpha() and i >= 2

        # Self-attention: punctuation self-attends weakly, content words strongly
        self_w = 1.0
        if query_is_punct:
            self_w = 0.3
        elif query_is_word:
            self_w = 1.5
        M[i, i] += self_w

        # Previous token, weak positional bias
        if i >= 1:
            M[i, i - 1] += 0.05

        # First-token sink (strongest for function words / early tokens)
        M[i, 0] += 0.15

        # Punctuation tends to look back at the sentence-initial token
        if query_is_punct and i > 0:
            M[i, 0] += 0.5

        # Second token strongly attends to the first (e.g., "upon" -> "Once")
        if i == 1:
            M[i, 0] += 1.0

        for j in range(i):
            # Same-word copy: attend to earlier occurrences, favoring recent ones
            if tokens[j] == tokens[i] or core(tokens[j]).lower() == core(tokens[i]).lower():
                dist = i - j
                M[i, j] += 0.6 / (1.0 + 0.05 * dist)
            # Punctuation attends to earlier punctuation
            if query_is_punct and is_punct(tokens[j]):
                M[i, j] += 0.08
            # Mild semantic/morphological similarity bonus
            sim = embedding_similarity(tokens, i, j, tokenizer)
            if sim > 0.3:
                M[i, j] += 0.1 * sim

    M = apply_causal_mask(M)
    return tokens, make_row_stochastic(M)
