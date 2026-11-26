def predict_attention_map(sentence: str, tokenizer):
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)

    # Identify name-like tokens (capitalized word tokens, not the first token)
    # and count how often each appears; a name occurring exactly once is
    # treated as the indirect object, a repeated one as the subject.
    counts = {}
    for t in tokens[1:]:
        core = t.lstrip("\u0120")
        if t.startswith("\u0120") and core[:1].isupper():
            counts[t] = counts.get(t, 0) + 1

    # Special-case detector: IOI-style sentence = a repeated subject name
    # plus a unique indirect-object name. In this regime the real head
    # sends most later-token attention to the first (sink) token and
    # largely ignores name tokens.
    has_repeated = any(c >= 2 for c in counts.values())
    has_single = any(c == 1 for c in counts.values())
    ioi_mode = has_repeated and has_single

    sink_boost = 15.0 if ioi_mode else 0.0
    name_scale = 0.0 if ioi_mode else 1.0

    raw = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(i + 1):
            w = 0.0
            # Positional sink on the first token
            if j == 0:
                w += 2.0 + sink_boost
            # Self-attention
            if j == i:
                w += 1.0
            # Previous-token attention
            if j == i - 1:
                w += 0.3
            # Name-selective attention (IO name strongly, subject name weakly)
            if j > 0 and tokens[j] in counts and j < i:
                if counts[tokens[j]] == 1:
                    w += 1.5 * name_scale
                else:
                    w += 0.4 * name_scale
            raw[i, j] = w

    mat = apply_causal_mask(raw)
    return tokens, make_row_stochastic(mat)
