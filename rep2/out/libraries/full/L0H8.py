def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    # Approximate L0H8 as a mix of:
    #  - a strong attention sink on the first token,
    #  - self-attention (diagonal),
    #  - a weaker previous-token component,
    #  - a bias toward the function-word/punctuation anchors " a" and ",",
    #  - attention to earlier repeats of the same word.
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    if n == 0:
        return tokens, np.zeros((0, 0))

    anchor_set = {"\u0120a", ","}
    norm = [t.lstrip("\u0120").lower() for t in tokens]

    # --- Special-case helpers (added; only fire on the patterns below) ---
    punct_chars = set(".,!?;:\"'")

    def _is_pa(t):
        # punctuation tokens (incl. multi-char like '!"') and the " a"/"," anchors
        s = t.lstrip("\u0120")
        return t in anchor_set or (len(s) > 0 and all(c in punct_chars for c in s))

    sent_end_chars = {".", "!", "?"}
    first_sent_end = None
    for k, t in enumerate(tokens):
        if t.lstrip("\u0120").rstrip('"') in sent_end_chars:
            first_sent_end = k
            break

    logits = np.full((n, n), -1e9, dtype=np.float64)
    for i in range(n):
        for j in range(i + 1):
            s = 0.0
            if j == 0:
                s += 3.0            # first-token sink
                # special case: sink weakens once the first sentence has ended
                if first_sent_end is not None and i > first_sent_end:
                    s -= 1.0
            if j == i:
                s += 2.0            # self-attention
            if j == i - 1:
                s += 0.5            # previous-token component
            if tokens[j] in anchor_set:
                s += 1.0            # " a" and "," anchors
            if j < i and norm[j] == norm[i] and norm[i] != "":
                s += 1.0            # repeated words (was->was, owl->owl)
            # special case: punctuation/anchor queries attend to earlier punctuation/anchors
            if _is_pa(tokens[i]) and _is_pa(tokens[j]):
                s += 1.0
            logits[i, j] = s

    # Softmax per row over the causal window
    m = logits.max(axis=1, keepdims=True)
    e = np.exp(logits - m)
    e = apply_causal_mask(e)
    attn = make_row_stochastic(e)
    attn = apply_causal_mask(attn)
    attn = make_row_stochastic(attn)
    return tokens, attn
