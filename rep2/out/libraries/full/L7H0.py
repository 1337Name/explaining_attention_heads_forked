def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    if n == 0:
        return tokens, np.zeros((0, 0))

    doc = spacy_parse(sentence)
    fwd = align_tokens_to_spacy(sentence, tokens, tokenizer)

    # Baseline: small uniform noise over the causal window
    W = np.full((n, n), 0.01)

    modifier_deps = {"amod", "advmod", "compound", "poss", "det", "nummod"}
    punct = set(".,!?;:")

    for i in range(n):
        # Attention sink on the first token (strongest at sentence boundaries)
        W[i, 0] += 0.25
        # Mild self-attention
        W[i, i] += 0.08
        # Previous-token bias, strongest for determiners / function words
        if i > 0:
            tok_str = tokens[i].replace("\u0120", "").strip().lower()
            if tok_str in {"a", "an", "the", "her", "his", "its", "my", "some", "was", "to"}:
                W[i, i - 1] += 0.35
            else:
                W[i, i - 1] += 0.15

        # Punctuation tends to attend to the sentence-initial token
        if tokens[i].replace("\u0120", "").strip() in punct:
            W[i, 0] += 0.5

    if n > 0:
        W[0, 0] += 1.0  # first token attends to itself

    # Syntactic component: modifiers attend to their spaCy head
    for i in range(n):
        if not fwd[i]:
            continue
        tok = doc[fwd[i][0]]
        if tok.dep_ not in modifier_deps:
            continue
        head = tok.head
        if head.i == tok.i:
            continue
        cands = [t for t in range(n) if head.i in fwd[t]]
        if not cands:
            continue
        j = min(cands)
        if j < i:
            W[i, j] += 0.4

    # Nouns/heads weakly attend to their modifiers (e.g. "food" -> "delicious")
    for i in range(n):
        if not fwd[i]:
            continue
        tok = doc[fwd[i][0]]
        for child in tok.children:
            if child.dep_ in ("amod", "advmod"):
                cands = [t for t in range(n) if child.i in fwd[t]]
                if cands:
                    j = min(cands)
                    if j < i:
                        W[i, j] += 0.25

    # Special case: in longer sentences the head sinks most of its attention
    # onto the first token for ordinary (non-modifier, non-punctuation) tokens,
    # and attends much less to the local window. Fires only for those rows.
    for i in range(2, n):
        if not fwd[i]:
            continue
        tok_dep = doc[fwd[i][0]].dep_
        clean = tokens[i].replace("\u0120", "").strip()
        if tok_dep in modifier_deps or clean in punct:
            continue
        W[i, 1:i] *= 0.5   # suppress local / previous-token mass
        W[i, 0] += 1.5     # strong sentence-initial sink

    W = apply_causal_mask(W)
    M = make_row_stochastic(W)
    return tokens, M
