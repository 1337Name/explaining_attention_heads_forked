def predict_attention_map(sentence: str, tokenizer):
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    if n == 0:
        return tokens, np.zeros((0, 0))

    # Linguistic features per model token (via spaCy alignment)
    doc = spacy_parse(sentence)
    align = align_tokens_to_spacy(sentence, tokens, tokenizer)
    pos = []
    for idxs in align:
        pos.append(doc[idxs[0]].pos_ if idxs else "X")

    raw = [t.replace("\u2581", "") for t in tokens]
    clean = [r.lower() for r in raw]
    # Shape rule: a single uppercase character (identifier-like, e.g. a label letter)
    is_ident = [len(r) == 1 and r.isupper() for r in raw]
    is_content = [p in ("NOUN", "PROPN") for p in pos]

    A = np.zeros((n, n))
    A[0, 0] = 1.0

    for i in range(1, n):
        # Attention sink on BOS; identifier-like tokens keep less mass on the sink
        bos = 0.6 if is_ident[i] else 0.85
        rest = 1.0 - bos

        w = np.zeros(i + 1)
        # Weak local attention to previous token and self
        w[i - 1] += 0.03
        w[i] += 0.02
        # Identifier-like tokens look back at the immediately preceding token
        if is_ident[i]:
            w[i - 1] += 0.3

        for j in range(1, i):
            # Earlier occurrence of the same surface token
            if clean[j] == clean[i] and clean[i] != "":
                w[j] += 0.02
            # Content words weakly attend to related earlier content words
            if is_content[i] and is_content[j]:
                sim = embedding_similarity(tokens, i, j, tokenizer)
                w[j] += 0.02 * max(0.0, sim)

        non_bos = w[1:]
        s = non_bos.sum()
        A[i, 0] = bos
        if s > 0:
            A[i, 1:i + 1] = non_bos / s * rest
        else:
            A[i, 1:i + 1] = rest / i

    A = apply_causal_mask(A)
    A = make_row_stochastic(A)
    return tokens, A
