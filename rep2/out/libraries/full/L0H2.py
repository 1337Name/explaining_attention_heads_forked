def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    M = np.zeros((n, n), dtype=np.float64)

    def clean(t):
        return t.replace("\u0120", "").replace("\u010a", "").strip().lower()

    special = {".", ",", "!", "?", "and"}
    is_special = [clean(t) in special for t in tokens]

    # --- Added: flags for the special-case handler ---
    boundary = {".", "!", "?", ","}
    is_boundary = [clean(t) in boundary for t in tokens]
    is_conj = [clean(t) == "and" for t in tokens]

    for i in range(n):
        # Self-attention: strongest on punctuation and conjunctions
        M[i, i] += 1.5 if is_special[i] else 0.8

        # First-token (attention sink / "Once", "Peter") pull, decaying with position
        first_w = 0.6 if i < 10 else 0.3
        M[i, 0] += first_w

        # Previous-token attention
        if i >= 1:
            M[i, i - 1] += 0.3

        # Attend to earlier sentence boundaries and conjunctions
        for j in range(i):
            if is_special[j]:
                M[i, j] += 0.15

        # Small uniform causal background
        M[i, : i + 1] += 0.01

        # --- Added special-case handler (fires only on the flagged patterns) ---
        # Content words rarely self-attend in the real head: damp their diagonal
        if not is_special[i]:
            M[i, i] *= 0.5

        # Stronger pull toward the first token (sink) for non-initial tokens
        if i >= 1:
            M[i, 0] += 0.4

        # Attend to the nearest earlier sentence boundary
        prev_b = [j for j in range(i) if is_boundary[j]]
        if prev_b:
            M[i, prev_b[-1]] += 0.4

        # Conjunctions link back to the nearest earlier conjunction
        if is_conj[i]:
            prev_c = [j for j in range(i) if is_conj[j]]
            if prev_c:
                M[i, prev_c[-1]] += 0.4

    M = apply_causal_mask(M)
    M = make_row_stochastic(M)
    return tokens, M
