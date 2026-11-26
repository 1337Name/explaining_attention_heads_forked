def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    clean = [t.lstrip("\u0120").lower() for t in tokens]
    punct = {".", "!", "?", ","}
    boundary_marks = {".", "!", "?"}

    # --- Added: detect multi-sentence narrative text (sink-dominant regime) ---
    function_words = {"a", "an", "the", "upon", "of", "in", "to", "was", "there",
                      "and", "with", "at", "for", "his", "her", "its", "it",
                      "he", "she", "they", "had", "from", "on"}
    n_boundaries = sum(1 for c in clean if c in boundary_marks)
    sink_mode = n_boundaries >= 2

    M = np.zeros((n, n), dtype=np.float64)
    last_boundary = -1  # index of most recent sentence-ending token before i

    for i in range(n):
        # Positional heads: previous token and self
        M[i, i] += 0.6
        if i > 0:
            M[i, i - 1] += 1.0

        # First-token sink; punctuation attends to it most strongly
        if clean[i] in punct:
            M[i, 0] += 0.9
        else:
            M[i, 0] += 0.3

        # Repeated tokens attend to earlier copies
        if clean[i] not in punct:
            for j in range(i):
                if clean[j] == clean[i]:
                    M[i, j] += 0.4

        # Content tokens weakly attend to the last sentence boundary
        if last_boundary >= 0 and clean[i] not in punct:
            M[i, last_boundary] += 0.2

        # Small uniform causal floor
        M[i, : i + 1] += 0.02

        # --- Added: sink-dominant special case (only fires in multi-sentence text) ---
        if sink_mode and i > 0:
            # Real heads route much more mass to the first token in narrative text
            M[i, 0] += 0.5
            # Content tokens do not copy from a preceding function word
            if clean[i] not in punct and clean[i] not in function_words \
                    and clean[i - 1] in function_words:
                M[i, i - 1] = max(M[i, i - 1] - 0.5, 0.0)

        if clean[i] in boundary_marks:
            last_boundary = i

    M = apply_causal_mask(M)
    return tokens, make_row_stochastic(M)
