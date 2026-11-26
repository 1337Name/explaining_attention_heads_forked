def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    if n == 0:
        return tokens, np.zeros((0, 0))

    # Linguistic features via spaCy alignment
    try:
        align = align_tokens_to_spacy(sentence, tokens, tokenizer)
        doc = spacy_parse(sentence)
        pos_per_tok = []
        for sids in align:
            if sids:
                pos_per_tok.append(doc[sids[0]].pos_)
            else:
                pos_per_tok.append("")
    except Exception:
        pos_per_tok = [""] * n

    def clean(t):
        return t.lstrip("\u0120").lstrip("##").strip()

    is_punct = np.array([clean(t) in {".", ",", "!", "?"} or t == "\u010a" or t == "Ċ"
                         for t in tokens], dtype=float)
    is_mod = np.array([p in ("ADJ", "ADV") for p in pos_per_tok], dtype=float)
    is_content = np.array([p in ("NOUN", "VERB", "PROPN") for p in pos_per_tok], dtype=float)

    # NEW: quote-span handler. Tokens inside an open quotation attend to the
    # opening quote mark. quote_src[i] = index of opening quote, or -1.
    quote_src = [-1] * n
    open_idx = None
    for i, t in enumerate(tokens):
        if clean(t) == '"':
            if open_idx is None:
                open_idx = i  # opening quote itself
            else:
                open_idx = None  # closing quote
            continue
        if open_idx is not None:
            quote_src[i] = open_idx

    M = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        # Attention-sink on the first token (strongest for early positions)
        sink = 1.0 + (3.0 if i <= 3 else 0.0)
        M[i, 0] += sink

        # NEW: later tokens also route substantial mass to the first token
        if i > 3:
            M[i, 0] += 2.5

        for j in range(i + 1):
            w = 0.03  # diffuse baseline
            if j == i:
                w += 0.5  # self-attention
            if j == i - 1:
                w += 0.2  # previous token
            if j < i and is_punct[j] > 0:
                w += 0.4  # sentence/clause boundaries
            if is_mod[j] > 0:
                w += 0.25  # modifiers
            if is_content[j] > 0 and j != i:
                w += 0.1
            M[i, j] += w

        # NEW: quoted-speech tokens attend to the opening quote mark
        if quote_src[i] >= 0:
            M[i, quote_src[i]] += 1.0

    M = apply_causal_mask(M)
    M = make_row_stochastic(M)
    return tokens, M
