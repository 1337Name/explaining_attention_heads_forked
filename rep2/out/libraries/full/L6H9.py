def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    if n == 0:
        return tokens, np.zeros((0, 0))

    doc = spacy_parse(sentence)
    aligned = align_tokens_to_spacy(sentence, tokens, tokenizer)

    M = np.zeros((n, n), dtype=np.float64)
    syntactic_row = np.zeros(n, dtype=bool)

    for i in range(n):
        # Attention-sink bias toward the first token (strongest pattern)
        if i > 0:
            M[i, 0] += 0.5
        # Self and previous-token (local) components
        M[i, i] += 0.15
        if i > 0:
            M[i, i - 1] += 0.15

        # Syntactic component: modifiers (adj/adv/det) attend to their head
        if aligned[i]:
            k = aligned[i][0]
            if k < len(doc):
                w = doc[k]
                if w.dep_ in ("amod", "advmod", "det") or w.pos_ in ("ADJ", "ADV"):
                    h = w.head.i
                    targets = [j for j in range(i) if h in aligned[j]]
                    if targets:
                        M[i, targets[-1]] += 0.3
                        syntactic_row[i] = True

        # Repetition / lexical-relative component
        ti = tokens[i].lstrip("\u0120").lower()
        for j in range(i):
            tj = tokens[j].lstrip("\u0120").lower()
            if ti and ti == tj:
                M[i, j] += 0.2
            elif i > 0 and j < i and embedding_similarity(tokens, i, j, tokenizer) > 0.6:
                M[i, j] += 0.05

    M = apply_causal_mask(M)
    M = make_row_stochastic(M)

    # Special-case handler: strong attention-sink regime.
    # Real attention in most rows concentrates on the first token, while the
    # repetition/local terms are largely absent. Rows without a detected
    # syntactic head are pushed toward the sink; syntactic rows keep more of
    # their structured mass.
    for i in range(1, n):
        if syntactic_row[i]:
            alpha = 0.6   # keep a larger share of the head-directed pattern
        else:
            alpha = 0.85  # dominant sink regime
        sink = np.zeros(n, dtype=np.float64)
        sink[0] = 1.0
        M[i] = (1.0 - alpha) * M[i] + alpha * sink

    M = apply_causal_mask(M)
    M = make_row_stochastic(M)
    return tokens, M
