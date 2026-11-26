def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    if n == 0:
        return tokens, np.zeros((0, 0))

    # Normalized surface forms (strip GPT2 space marker)
    norm = [t.replace("\u0120", "").replace("\u010a", "").lower() for t in tokens]

    # Weights for the mixture components
    W_SINK = 0.45    # attention sink on first token
    W_SELF = 0.15    # self attention
    W_PREV = 0.15    # previous token
    W_REP = 0.40     # attend to most recent earlier copy of same/similar word
    W_SIM = 0.20     # embedding-similar earlier word (weaker repeat)
    W_BG = 0.01      # small uniform background over causal context

    # Added: late-sentence sink regime (real head is sink-dominated after the opening)
    SINK_LATE = 0.85
    W_SELF_LATE = 0.05
    W_PREV_LATE = 0.03
    SINK_THERE = 0.30   # "there" after "time" splits mass between sink and "time"
    W_THERE_TIME = 0.45

    M = np.zeros((n, n), dtype=np.float64)

    for i in range(n):
        # Background causal spread
        M[i, : i + 1] += W_BG / (i + 1)

        # NEW: sink-dominated regime for tokens beyond the opening few
        if i >= 3:
            M[i, 0] += SINK_LATE
            M[i, i] += W_SELF_LATE
            M[i, i - 1] += W_PREV_LATE

            # Special case: "there" tends to look back at "time" in "Once upon a time, there..."
            if norm[i] == "there":
                time_idx = [j for j in range(i) if norm[j] == "time"]
                if time_idx:
                    M[i, 0] -= (SINK_LATE - SINK_THERE)
                    M[i, time_idx[-1]] += W_THERE_TIME
            continue

        # Attention sink on first token
        M[i, 0] += W_SINK

        # Self and previous token
        M[i, i] += W_SELF
        if i >= 1:
            M[i, i - 1] += W_PREV

        # Repetition / lexical relatives: most recent matching earlier token
        rep_found = False
        for j in range(i - 1, -1, -1):
            if norm[j] and norm[j] == norm[i] and j != i:
                M[i, j] += W_REP
                rep_found = True
                break
        if not rep_found and i >= 2:
            # Embedding-similar earlier word (only if no exact repeat)
            best_j, best_s = -1, 0.0
            for j in range(i - 1, max(-1, i - 25), -1):
                if norm[j] == norm[i] or not norm[j].isalpha() or not norm[i].isalpha():
                    continue
                s = embedding_similarity(tokens, i, j, tokenizer)
                if s > best_s:
                    best_s, best_j = s, j
            if best_j >= 0 and best_s > 0.3:
                M[i, best_j] += W_SIM * best_s

    M = apply_causal_mask(M)
    return tokens, make_row_stochastic(M)
