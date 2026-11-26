def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    # Normalized token strings (strip GPT2 space marker, lowercase)
    norm = [t.replace("\u0120", "").replace("\u010a", "").lower() for t in tokens]

    M = np.full((n, n), 0.02, dtype=np.float64)  # weak diffuse background

    for i in range(n):
        # Self-attention dominates many rows
        M[i, i] += 1.0
        # First-token attention sink (strongest for early positions)
        early_boost = 1.0 if i < 4 else 0.4
        M[i, 0] += 0.3 * early_boost
        # Previous-token attention
        if i > 0:
            M[i, i - 1] += 0.2
        # Attention to earlier occurrences of the same word
        if norm[i]:
            for j in range(i):
                if norm[j] == norm[i]:
                    M[i, j] += 1.5
        # Mild bias toward sentence-level boundaries (periods/commas)
        if norm[i] in (".", ","):
            for j in range(i):
                if norm[j] in (".", ","):
                    M[i, j] += 0.2

    # --- Special-case handler: dominant first-token sink ---
    # In the real head, most non-initial tokens send the bulk of their mass
    # to the first position, and self-attention is weak. Apply this only to
    # rows after the first token; row 0 and all other weights are unchanged.
    SINK_MASS = 4.0   # extra mass routed to the first token
    SELF_DAMP = 0.1   # shrink self-attention in sink rows
    for i in range(1, n):
        M[i, i] *= SELF_DAMP
        M[i, 0] += SINK_MASS

    M = apply_causal_mask(M)
    return tokens, make_row_stochastic(M)
