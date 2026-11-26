def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    if n == 0:
        return tokens, np.zeros((0, 0))

    clean = [t.lstrip("\u0120").lstrip().lower() for t in tokens]

    # Linguistic features from spaCy, aligned to model tokens
    try:
        doc = spacy_parse(sentence)
        fwd = align_tokens_to_spacy(sentence, tokens, tokenizer)
        is_noun = np.zeros(n, dtype=bool)
        for ti, sids in enumerate(fwd):
            for si in sids:
                if si < len(doc) and doc[si].pos_ in ("NOUN", "PROPN"):
                    is_noun[ti] = True
    except Exception:
        is_noun = np.zeros(n, dtype=bool)

    M = np.zeros((n, n), dtype=np.float64)
    boundary = {".", "!", "?"}

    # Special-case: narrative opener ("Once upon a time ...") turns the head into
    # a strong first-token sink. Only fires for this pattern.
    sink_mode = n > 1 and clean[0] == "once"

    for i in range(n):
        # Positional components: self, previous token, first-token sink
        M[i, i] += 0.12
        if i > 0:
            M[i, i - 1] += 0.25
        M[i, 0] += 0.30

        # Sink-mode adjustment: extra mass on the opener, less on the previous token
        if sink_mode and i > 0:
            M[i, 0] += 0.50
            M[i, i - 1] -= 0.125

        # Same-token / repeated-word attention (most recent match)
        for j in range(i - 1, -1, -1):
            if clean[j] == clean[i] and clean[i] != "":
                M[i, j] += 0.10
                break

        # Sentence-boundary attention: tokens attend to last sentence-ending punct
        for j in range(i - 1, -1, -1):
            if clean[j] in boundary:
                if j != i:
                    M[i, j] += 0.10
                break

        # Commas attend to previous comma
        if clean[i] == ",":
            for j in range(i - 1, -1, -1):
                if clean[j] == ",":
                    M[i, j] += 0.15
                    break

        # Syntactic-ish: content/function words attend to most recent noun
        for j in range(i - 1, -1, -1):
            if is_noun[j]:
                if j != i:
                    M[i, j] += 0.08
                break

        # Weak uniform background over preceding tokens
        M[i, : i + 1] += 0.02

    M = apply_causal_mask(M)
    M = make_row_stochastic(M)
    return tokens, M
