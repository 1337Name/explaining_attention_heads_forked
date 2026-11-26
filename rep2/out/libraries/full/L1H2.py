def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    if n == 0:
        return tokens, np.zeros((0, 0))

    # Positions of sentence-boundary / clause punctuation tokens
    punct = set()
    for k, t in enumerate(tokens):
        clean = t.replace("\u0120", "").strip()
        if clean in {".", ",", "!", "?", ";"}:
            punct.add(k)

    M = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        # Attention sink on the first token (original default)
        sink = 0.45
        # Targeted handler: the sink is strong only near the sentence start.
        # Later rows show almost no attention to token 0, so move that mass
        # onto clause boundaries and the current token.
        moved = 0.0
        if i >= 10:
            moved = 0.40
            sink -= moved
        # Early tokens (first few positions) attend very strongly to the sink
        if 1 <= i <= 2:
            sink += 0.20

        M[i, 0] += sink
        # Self-attention diagonal (original)
        M[i, i] += 0.25
        # Previous-token component (original)
        if i - 1 >= 0:
            M[i, i - 1] += 0.10
        # Most recent punctuation token (original)
        prev_punct = [p for p in punct if p <= i and p != i]
        if prev_punct:
            M[i, max(prev_punct)] += 0.12
            if moved > 0:
                M[i, max(prev_punct)] += 0.5 * moved
        if moved > 0:
            # Remaining redistributed mass goes to the current token
            M[i, i] += 0.5 * moved
        # Diffuse causal background over all previous tokens (original)
        M[i, : i + 1] += 0.08 / (i + 1)

    M = apply_causal_mask(M)
    M = make_row_stochastic(M)
    return tokens, M
