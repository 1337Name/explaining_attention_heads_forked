def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    M = np.zeros((n, n), dtype=np.float64)

    # Detect the sentence-initial attention-sink regime: the first token is a
    # word-like token (not punctuation/whitespace). In this regime the head
    # routes most mass to token 0, with sink strength decaying with position,
    # and real self-attention is weak.
    first_clean = tokens[0].lstrip("\u0120").strip() if tokens else ""
    sink_mode = n > 1 and len(first_clean) > 0 and first_clean[0].isalpha()

    if sink_mode:
        for i in range(n):
            # Same small uniform background over the causal prefix
            M[i, : i + 1] += 0.01

            # Position-dependent attention sink on the first token
            # (strong near the start, decaying toward a floor of ~0.55)
            sink_w = 0.55 + 0.40 * np.exp(-0.15 * max(i - 1, 0)) if i >= 1 else 1.0
            M[i, 0] += sink_w

            # Self-attention is weak in this regime (original 0.30 over-predicts)
            M[i, i] += 0.05

            # Weak previous-token component
            if i >= 1:
                M[i, i - 1] += 0.02

            # Repeated-word and sentence-boundary terms kept from the original,
            # scaled down so they do not compete with the sink
            for j in range(i - 1, -1, -1):
                if tokens[j] == tokens[i] and j != i:
                    M[i, j] += 0.10
                    break

            for j in range(i - 1, -1, -1):
                if tokens[j] == ".":
                    if j != i:
                        M[i, j] += 0.05
                    break
    else:
        for i in range(n):
            # Small uniform background over the causal prefix
            M[i, : i + 1] += 0.01

            # Attention sink on the first token
            M[i, 0] += 0.15

            # Self-attention
            M[i, i] += 0.30

            # Previous token (weak local component)
            if i >= 1:
                M[i, i - 1] += 0.10

            # Most recent earlier copy of the same token (repeated-word attention)
            for j in range(i - 1, -1, -1):
                if tokens[j] == tokens[i] and j != i:
                    M[i, j] += 0.50
                    break

            # Most recent sentence-boundary token (period)
            for j in range(i - 1, -1, -1):
                if tokens[j] == ".":
                    if j != i:
                        M[i, j] += 0.25
                    break

    M = apply_causal_mask(M)
    M = make_row_stochastic(M)
    return tokens, M
