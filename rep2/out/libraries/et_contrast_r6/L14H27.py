def predict_attention_map(sentence: str, tokenizer):
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    M = np.zeros((n, n), dtype=np.float64)

    def clean_tok(t):
        return t.replace("\u2581", "")

    cleans = [clean_tok(t) for t in tokens]
    lows = [c.lower() for c in cleans]
    # Punctuation-only tokens and clause delimiters (general token shape).
    is_punct = [len(c) > 0 and all(not ch.isalnum() for ch in c) for c in cleans]
    is_delim = [("," in t or "." in t) for t in cleans]

    # Part-of-speech per model token (from spaCy alignment).
    doc = spacy_parse(sentence)
    al = align_tokens_to_spacy(sentence, tokens, tokenizer)
    pos = []
    for i in range(n):
        if al[i]:
            pos.append(doc[al[i][0]].pos_)
        else:
            pos.append(None)

    # Attention-sink mass depends on the token's syntactic class:
    # function words / punctuation send most mass to the sink, content words less.
    sink_by_pos = {
        "AUX": 0.87, "ADP": 0.86, "DET": 0.86, "PUNCT": 0.86,
        "PRON": 0.85, "CCONJ": 0.86, "SCONJ": 0.86,
        "NOUN": 0.78, "PROPN": 0.78, "ADJ": 0.80,
        "VERB": 0.82, "NUM": 0.80,
    }

    # Locate the query identifier in the final segment (after the last period).
    dot_idx = [j for j, t in enumerate(tokens) if "." in t]
    seg_start = dot_idx[-1] + 1 if dot_idx else 0
    cand = None
    for j in range(seg_start, n):
        clean = cleans[j]
        if clean.isalpha() and clean.isupper() and len(clean) <= 2 and j > 0:
            cand = j

    for i in range(n):
        if i == 0:
            M[0, 0] = 1.0
            continue

        side = np.zeros(i + 1)
        # Weak locality: previous token and self.
        side[i - 1] += 0.05
        side[i] += 0.02
        # Early content-token bias that decays with distance from the start.
        if i >= 2:
            side[1] += 0.12 * np.exp(-i / 4.0)

        # Earlier tokens with the same surface form: spread uniformly.
        if lows[i]:
            matches = [j for j in range(1, i) if lows[j] == lows[i]]
            for j in matches:
                side[j] += 0.10 / len(matches)

        # Earlier tokens with the same part of speech: spread uniformly.
        if pos[i] is not None:
            pm = [j for j in range(1, i) if pos[j] == pos[i]]
            for j in pm:
                side[j] += 0.06 / len(pm)

        # Non-delimiter tokens attend to the most recent clause delimiter.
        if not is_punct[i]:
            delims = [j for j in range(1, i) if is_delim[j]]
            if delims:
                side[delims[-1]] += 0.08

        # Weak attention to embedding-similar earlier tokens.
        for j in range(1, i - 1):
            if side[j] == 0 and embedding_similarity(tokens, i, j, tokenizer) > 0.5:
                side[j] += 0.02

        side[0] = 0.0
        s = side.sum()
        sink = sink_by_pos.get(pos[i], 0.84) if pos[i] is not None else 0.84
        row = np.zeros(i + 1)
        if s > 0:
            row = side / s * (1.0 - sink)
        row[0] = sink if s > 0 else 1.0

        # Query positions after the identifier copy its identity from it.
        if cand is not None and i > cand:
            if i == cand + 1:
                row = row * 0.15
                row[cand] += 0.85
            else:
                row = row * 0.05
                row[cand] += 0.95

        M[i, : i + 1] = row

    M = apply_causal_mask(M)
    M = make_row_stochastic(M)
    return tokens, M
