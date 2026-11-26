def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    # Normalized word identity: strip GPT2 space marker, lowercase
    norm = [t.lstrip("\u0120").lower() for t in tokens]

    M = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        # --- Special-case handler: attention-sink regime (i >= 5) ---
        # Real head sends ~0.8-0.96 of mass to the first token for nearly all
        # positions after the opening, and almost none to self/repeats.
        # The original code (sink bonus only for i < 5, full diagonal) misses
        # this, so for i >= 5 we keep the sink structure and damp the
        # self/repeat/morphological terms. Positions 0-4 are unchanged.
        sink_regime = i >= 5
        diag_w = 0.02 if sink_regime else 0.35
        repeat_scale = 0.05 if sink_regime else 1.0

        # Self-attention (diagonal) is a dominant component in the early regime
        M[i, i] += diag_w
        # Weak previous-token attention
        if i > 0:
            M[i, i - 1] += 0.05
        # First-token (attention sink) baseline
        M[i, 0] += 0.08
        # Early tokens strongly attend to the first token ("Once")
        if i < 5:
            M[i, 0] += 1.0
        elif sink_regime:
            # Extend the strong sink to all later positions
            M[i, 0] += 1.0

        # Find most recent earlier occurrence of the same word
        last_match = None
        for j in range(i - 1, -1, -1):
            if norm[j] and norm[j] == norm[i]:
                last_match = j
                break
        for j in range(i):
            if norm[j] and norm[j] == norm[i]:
                # Strong link to most recent repeat, weaker to older repeats
                w = 0.9 if j == last_match else 0.2
                M[i, j] += w * repeat_scale
            elif norm[j] and norm[i] and len(norm[j]) > 2 and len(norm[i]) > 2:
                # Morphological / semantic relatives (hug/hugged, eat/eating)
                # Only check when there is some string overlap to limit cost
                if norm[j][:3] == norm[i][:3]:
                    sim = embedding_similarity(tokens, i, j, tokenizer)
                    if sim > 0.4:
                        M[i, j] += 0.3 * sim * repeat_scale

    M = apply_causal_mask(M)
    M = make_row_stochastic(M)
    return tokens, M
