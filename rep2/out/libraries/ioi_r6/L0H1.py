def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    if n == 0:
        return tokens, np.zeros((0, 0))

    # --- Original: detect a sentence-initial subordinator/adverbial opener
    # (e.g. "While ...", "Then, ..."). For these the real head does NOT
    # sink attention to position 0, and self/repeat attention is sharper.
    opener_detected = False
    if n > 1:
        doc = spacy_parse(sentence)
        if len(doc) > 0 and doc[0].dep_ in ("mark", "advmod") \
                and doc[0].pos_ in ("SCONJ", "ADV"):
            opener_detected = True
    self_boost = 1.0 if opener_detected else 0.0
    repeat_bonus = 2.5 if opener_detected else 2.0
    sink_bonus = 0.0 if opener_detected else 1.5

    # --- Original: opener-only special case for self and position-1 weights.
    if opener_detected:
        self_extra = 1.5
        pos1_bonus = 0.0
    else:
        self_extra = 0.0
        pos1_bonus = 0.4

    # Log-score matrix: higher score -> more attention weight after softmax.
    scores = np.zeros((n, n), dtype=np.float64)

    for i in range(n):
        # Strong self-attention (dominant pattern in all examples).
        scores[i, i] = 3.0 + self_boost + self_extra

        # First-token sink (e.g. 'Then' / 'While' at position 0).
        scores[i, 0] += sink_bonus

        # Comma/punctuation at position 1 often receives weak attention.
        if n > 1:
            scores[i, 1] += pos1_bonus

        # Attend to earlier occurrences of the same (or very similar) token.
        for j in range(i):
            if tokens[j] == tokens[i]:
                scores[i, j] += repeat_bonus
                if opener_detected and tokens[i].strip():
                    scores[i, j] += max(0.0, (3.0 + self_boost) - repeat_bonus)
            elif tokens[i].strip() and tokens[j].strip():
                sim = embedding_similarity(tokens, i, j, tokenizer)
                if sim > 0.6:
                    scores[i, j] += 1.0 * sim

    # --- Added: special case for opener sentences only. A repeated content
    # token in the second clause splits its attention roughly evenly between
    # itself and its most recent earlier copy, so lift that copy's score to
    # tie with self. All other weights are left as they are.
    if opener_detected:
        for i in range(n):
            if not tokens[i].strip():
                continue
            prev = [j for j in range(i) if tokens[j] == tokens[i]]
            if prev:
                j = prev[-1]
                scores[i, j] = max(scores[i, j], scores[i, i])

    # Causal softmax over allowed (j <= i) positions.
    mask = np.tril(np.ones((n, n), dtype=bool))
    neg_inf = -1e9
    masked = np.where(mask, scores, neg_inf)
    masked = masked - masked.max(axis=1, keepdims=True)
    weights = np.exp(masked) * mask
    attn = weights / weights.sum(axis=1, keepdims=True)

    attn = make_row_stochastic(apply_causal_mask(attn))
    return tokens, attn
