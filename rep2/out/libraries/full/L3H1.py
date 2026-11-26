def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    if n == 0:
        return tokens, np.zeros((0, 0))

    clean = [t.replace("\u0120", "").strip().lower() for t in tokens]
    end_punct = {".", "!", "?", "!\"", ".\"", "?\""}
    is_boundary = [
        (t in end_punct) or t.endswith(".") or t.endswith("!") or t.endswith("?")
        for t in clean
    ]
    determiners = {"a", "the", "an"}
    function_like = determiners | {
        ",", ".", "!", "?", "\"", "'", "s", "and", "to", "of", "in", "on",
        "with", "was", "were", "is", "he", "she", "it", "they", "her", "his",
        "by", "for", "at", "from", "that", "who", "so", "all", "had", "did",
    }

    # --- Special-case handler: multi-sentence inputs -----------------------
    # Detected pattern: once a sentence has ended, the head sinks heavily into
    # the opening token and barely attends to earlier sentence boundaries.
    # Only this path changes; single-sentence inputs take the original path.
    multi_sentence = any(is_boundary[:-1]) if n > 1 else False
    sink_mode = multi_sentence
    boundary_w = 0.4 if sink_mode else 1.2     # original: 1.2
    old_boundary_w = 0.0 if sink_mode else 0.15  # original: 0.15
    sink_boost = 0.8 if sink_mode else 0.0     # extra first-token weight

    scores = np.zeros((n, n), dtype=np.float64)

    last_boundary = -1          # most recent sentence-ending token strictly before i
    sent_start = 0              # first token index of the current sentence
    last_det = -1               # most recent determiner index
    for i in range(n):
        # first token: strong pull for early positions, weaker later
        scores[i, 0] += 1.5 if i <= 3 else 0.4
        if sink_mode and i > 3:
            scores[i, 0] += sink_boost

        # attention to the first token of the current sentence
        if i > sent_start:
            scores[i, sent_start] += 0.5

        # attention to the most recent sentence boundary (and older ones weakly)
        if last_boundary >= 0:
            scores[i, last_boundary] += boundary_w
        for j in range(i):
            if is_boundary[j] and j != last_boundary:
                scores[i, j] += old_boundary_w

        # local / self / previous-token behavior
        scores[i, i] += 0.3
        if i > 0:
            scores[i, i - 1] += 0.2

        # lexical repeats
        for j in range(i):
            if clean[j] == clean[i] and clean[i]:
                scores[i, j] += 0.5

        # content words attend to nearest preceding determiner
        if clean[i] not in function_like and last_det >= 0 and last_det < i:
            scores[i, last_det] += 0.4

        # small uniform component for numerical smoothing
        scores[i, : i + 1] += 0.01

        # update running state after processing token i
        if clean[i] in determiners:
            last_det = i
        if is_boundary[i]:
            last_boundary = i
            sent_start = i + 1

    scores = apply_causal_mask(scores)
    return tokens, make_row_stochastic(scores)
