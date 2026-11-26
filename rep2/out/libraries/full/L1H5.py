def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    clean = [t.lstrip("\u0120").lstrip("##") for t in tokens]
    is_punct = [len(c) > 0 and all(not ch.isalnum() for ch in c) for c in clean]
    is_content = [len(c) > 0 and not is_punct[k] and c.isalpha() and len(c) > 3
                  for k, c in enumerate(clean)]

    # Special-case handler: the head behaves as a strong first-token sink and
    # punctuation-seeking head in longer narrative text, while self-attention
    # and exact-repeat attention are much weaker than the default assumes.
    # Only fires when the sentence has at least one punctuation mark and
    # more than a few tokens; otherwise the default weights are used.
    sink_mode = n > 4 and any(is_punct)

    M = np.full((n, n), 1e-3)
    last_punct = -1
    for i in range(n):
        # Attention sink on the first token, strongest near the start
        M[i, 0] += 0.5 if i < 4 else 0.25
        if sink_mode and i > 0:
            # Extra sink mass: the real head sends a large share to token 0
            M[i, 0] += 0.5
        # Self-attention, stronger for punctuation and function-like tokens
        if sink_mode and not is_punct[i]:
            M[i, i] += 0.3          # reduced from 0.6 for non-punctuation
        else:
            M[i, i] += 1.0 if is_punct[i] else 0.6
        for j in range(i):
            # Attend to earlier identical tokens
            if clean[j] and clean[j] == clean[i]:
                M[i, j] += 0.2 if sink_mode else 0.8
            # Mild recency bias
            M[i, j] += 0.1 * np.exp(-(i - j) / 8.0)
            # Content words attend to semantically related earlier content words
            if is_content[i] and is_content[j]:
                sim = embedding_similarity(tokens, i, j, tokenizer)
                if sim > 0:
                    M[i, j] += 0.3 * sim
        # Punctuation attends to the most recent earlier punctuation mark
        if is_punct[i] and last_punct >= 0:
            M[i, last_punct] += 0.5
        # Special case: non-punctuation tokens also attend to the most recent
        # punctuation mark (clause boundary), which the real head does often
        if sink_mode and not is_punct[i] and last_punct >= 0:
            M[i, last_punct] += 0.3
        if is_punct[i]:
            last_punct = i

    M = apply_causal_mask(M)
    M = make_row_stochastic(M)
    return tokens, M
