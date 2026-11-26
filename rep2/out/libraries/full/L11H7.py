def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    # Normalized surface forms: strip GPT2 space marker, lowercase
    clean = [t.replace("\u0120", "").replace("\u010a", "").lower() for t in tokens]
    punct = {".", "!", "?", '!"', '?"', '."', ",", ""}
    sent_end = {".", "!", "?", '!"', '?"', '."'}

    M = np.zeros((n, n), dtype=np.float64)
    last_boundary = -1  # most recent sentence-ending token strictly before i

    for i in range(n):
        # First-token sink (strongest pattern in the examples)
        M[i, 0] += 2.0
        # Self-attention
        M[i, i] += 1.0
        # Previous-token attention (weaker)
        if i > 0:
            M[i, i - 1] += 0.5
        # Attend to the most recent sentence boundary
        if last_boundary >= 0:
            M[i, last_boundary] += 1.0
        # Repeated content words attend back to earlier occurrences
        if clean[i] and clean[i] not in punct:
            for j in range(i):
                if clean[j] == clean[i]:
                    M[i, j] += 1.0

        # Special case: ordinary (non-boundary) tokens after the first position
        # strongly attend to the first-token sink, which the base weights
        # under-represent.
        if i > 0 and clean[i] not in sent_end:
            M[i, 0] += 12.0

        if clean[i] in sent_end:
            last_boundary = i

    M = apply_causal_mask(M)
    return tokens, make_row_stochastic(M)
