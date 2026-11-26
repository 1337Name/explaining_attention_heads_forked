def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)

    # Punctuation keys that the head tends to attend to
    punct = {",", ".", "!", "?", '."', '?"', '!"', ',"'}
    is_punct = np.array([t.lstrip("\u0120") in punct or t in punct for t in tokens])
    clean = [t.lstrip("\u0120") for t in tokens]

    M = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(i + 1):
            w = 0.02  # small diffuse background over the causal prefix
            if j == 0:
                w += 0.6          # strong attention sink to the first token
            elif j == 1:
                w += 0.2          # second token ("upon") gets a mild boost
            if j == i:
                w += 0.5          # self-attention
            if j == i - 1:
                w += 0.3          # previous-token attention
            if is_punct[j] and j > 0:
                w += 0.3          # punctuation as secondary keys

            # --- Targeted special cases (fire only on the detected patterns) ---
            # (a) Early tokens keep a much stronger sink to the first token.
            if i < 5 and j == 0 and i > 0:
                w += 0.25
            # (b) Repeated surface forms (e.g. "a" ... "a") attend to each other weakly.
            if j < i - 1 and clean[j] == clean[i] and clean[i] != "" and not is_punct[i]:
                w += 0.08
            # (c) Punctuation queries do not self-attend as strongly as the
            #     generic punctuation-key bonus implies.
            if j == i and is_punct[i] and i > 0:
                w = max(w - 0.3, 0.0)

            M[i, j] = w

    M = apply_causal_mask(M)
    M = make_row_stochastic(M)
    return tokens, M
