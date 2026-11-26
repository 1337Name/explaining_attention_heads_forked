def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)

    # Part-of-speech per model token (first overlapping spaCy token)
    doc = spacy_parse(sentence)
    align = align_tokens_to_spacy(sentence, tokens, tokenizer)
    pos = []
    for idxs in align:
        pos.append(doc[idxs[0]].pos_ if idxs else "X")

    FUNCTION_POS = {"DET", "AUX", "ADP", "PUNCT", "PRON", "CCONJ",
                    "SCONJ", "PART", "SPACE"}

    SELF_W = 0.03        # small self-attention
    PREV_W = 0.02        # very weak previous-token bonus
    FRESH_SINK = 0.87    # sink mass for tokens with no earlier copy
    FRESH_SPREAD = 0.08  # residual for fresh tokens, spread over same-POS tokens

    mat = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        row = np.zeros(i + 1, dtype=np.float64)
        if i == 0:
            row[0] = 1.0
            mat[i, : i + 1] = row
            continue

        # earlier occurrences of the same token (exclude the sink at index 0)
        prev_occ = [j for j in range(1, i) if tokens[j] == tokens[i]]

        raw = tokens[i].lstrip("\u2581")
        is_capitalized = len(raw) > 0 and raw[0].isupper()

        # Copy mass and recency decay: function words re-attend to many
        # earlier copies; capitalized proper-noun-like tokens focus on the
        # most recent copy.
        if pos[i] in FUNCTION_POS:
            rep_mass, decay = 0.6, 0.7
        elif is_capitalized and pos[i] == "PROPN":
            rep_mass, decay = 0.85, 0.35
        else:
            rep_mass, decay = 0.4, 0.35

        self_w = SELF_W
        prev_w = PREV_W

        row[i] += self_w
        row[i - 1] += prev_w

        if prev_occ:
            copies = prev_occ[::-1]  # most recent first
            w = np.array([decay ** r for r in range(len(copies))], dtype=np.float64)
            w = w / w.sum()
            for j, wj in zip(copies, w):
                row[j] += rep_mass * wj
            bos = max(0.0, 1.0 - rep_mass - self_w - prev_w)
            row[0] += bos
        else:
            # Fresh token: strong sink, small residual to earlier tokens of the same POS
            row[0] += FRESH_SINK
            residual = max(0.0, 1.0 - FRESH_SINK - self_w - prev_w)
            same_pos = [j for j in range(1, i) if pos[j] == pos[i]]
            if same_pos:
                for j in same_pos:
                    row[j] += residual / len(same_pos)
            else:
                row[0] += residual

        mat[i, : i + 1] = row

    mat = apply_causal_mask(mat)
    mat = make_row_stochastic(mat)
    return tokens, mat
