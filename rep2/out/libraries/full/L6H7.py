def predict_attention_map(sentence: str, tokenizer):
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    if n == 0:
        return tokens, np.zeros((0, 0))

    doc = spacy_parse(sentence)
    fwd = align_tokens_to_spacy(sentence, tokens, tokenizer)
    inv = align_spacy_to_tokens(sentence, tokens, tokenizer)

    content_pos = {"NOUN", "PROPN", "VERB", "ADJ", "NUM"}
    function_pos = {"PUNCT", "DET", "ADP", "PRON", "AUX", "CCONJ",
                    "SCONJ", "PART", "ADV", "SPACE", "X"}

    # Per-token POS and syntactic head (mapped back to model tokens)
    tok_pos = []
    tok_head = []
    for i in range(n):
        sids = fwd[i]
        if sids:
            w = doc[sids[0]]
            tok_pos.append(w.pos_)
            h = w.head.i
            hm = inv[h] if h < len(inv) else []
            if hm and hm[0] != i:
                tok_head.append(hm[0])
            else:
                tok_head.append(None)
        else:
            tok_pos.append("X")
            tok_head.append(None)

    M = np.zeros((n, n), dtype=np.float64)
    lower = [t.lstrip("\u0120").lower() for t in tokens]

    for i in range(n):
        w = np.zeros(n, dtype=np.float64)

        # Attention sink on the first token, strongest for early tokens
        if i > 0:
            w[0] += 1.0 if i < 4 else 0.15

        # Self and previous-token positional components
        w[i] += 0.3
        if i > 0:
            w[i - 1] += 0.15

        if tok_pos[i] in function_pos:
            # Function words / punctuation attend to nearest previous content word
            for j in range(i - 1, -1, -1):
                if tok_pos[j] in content_pos:
                    w[j] += 0.5
                    break
        else:
            # Content words attend to their syntactic head if it precedes them
            h = tok_head[i]
            if h is not None and h < i:
                w[h] += 0.3
            # Repeated/related earlier content words
            for j in range(i - 1, -1, -1):
                if lower[j] and lower[j] == lower[i]:
                    w[j] += 0.3
                    break

        # Small diffuse causal background
        w[: i + 1] += 0.01

        # --- Special-case handler: late-position sink regime ---
        # Real heads put most of each row on the first token ("Once"), and
        # the head/repeat/content-word bonuses above are over-strong on
        # specific tokens. For rows past the short prefix, boost the sink
        # and damp the non-sink, non-self, non-previous bonuses.
        if i >= 4:
            keep = np.zeros(n, dtype=bool)
            keep[0] = True
            keep[i] = True
            keep[i - 1] = True
            damp = (~keep) & (np.arange(n) <= i)
            w[damp] *= 0.3
            w[0] += 1.0

        M[i] = w

    M = apply_causal_mask(M)
    M = make_row_stochastic(M)
    return tokens, M
