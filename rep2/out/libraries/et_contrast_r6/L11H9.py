def predict_attention_map(sentence: str, tokenizer):
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    if n == 0:
        return tokens, np.zeros((0, 0))

    doc = spacy_parse(sentence)
    align = align_tokens_to_spacy(sentence, tokens, tokenizer)

    is_punct = np.zeros(n)
    is_verb = np.zeros(n)
    is_content = np.zeros(n)
    after_prep = np.zeros(n)
    clause = np.zeros(n, dtype=int)
    keys = []
    clause_starts = [0]
    c = 0
    for i in range(n):
        idxs = [k for k in align[i] if k < len(doc)]
        pos_tags = [doc[k].pos_ for k in idxs]
        deps = [doc[k].dep_ for k in idxs]
        pos = pos_tags[0] if pos_tags else "X"
        dep = deps[0] if deps else "X"
        keys.append((pos, dep))
        if any(p == "PUNCT" for p in pos_tags) or tokens[i] in (",", "."):
            is_punct[i] = 1.0
        if any(p in ("AUX", "VERB") for p in pos_tags):
            is_verb[i] = 1.0
        if any(p in ("PROPN", "NOUN", "X", "SYM", "NUM") for p in pos_tags) or not pos_tags:
            is_content[i] = 1.0
        clause[i] = c
        if is_punct[i] > 0:
            c += 1
            clause_starts.append(i + 1)

    for i in range(1, n):
        idxs = [k for k in align[i - 1] if k < len(doc)]
        if any(doc[k].pos_ == "ADP" for k in idxs):
            after_prep[i] = 1.0

    scores = np.zeros((n, n))
    for i in range(n):
        # Nearest preceding verb/auxiliary inside the same clause.
        head = None
        for j in range(i - 1, -1, -1):
            if clause[j] != clause[i]:
                break
            if is_verb[j] > 0:
                head = j
                break

        # Most recent earlier token with the same role.
        same_role_j = None
        for j in range(i - 1, -1, -1):
            if keys[j] == keys[i]:
                same_role_j = j
                break

        # Most recent earlier occurrence of the identical token.
        same_tok_j = None
        for j in range(i - 1, -1, -1):
            if tokens[j] == tokens[i]:
                same_tok_j = j
                break

        # Same offset inside the previous clause (clause-parallel structure).
        parallel_j = None
        ci = clause[i]
        if ci >= 1 and ci < len(clause_starts):
            offset = i - clause_starts[ci]
            prev_start = clause_starts[ci - 1]
            prev_end = clause_starts[ci]  # exclusive
            cand = prev_start + offset
            if prev_start <= cand < prev_end:
                parallel_j = cand

        for j in range(i + 1):
            if j == 0:
                # BOS sink: weaker for content tokens, slightly stronger for punctuation.
                s = 4.0
                if is_punct[i] > 0:
                    s += 0.5
                if is_content[i] > 0:
                    s -= 0.5
            else:
                s = 0.0
                # Diffuse recency kernel instead of a sharp previous-token spike.
                s += 0.12 * np.exp(-(i - j) / 4.0)
                if j == i - 1:
                    s += 0.15
                if j == i:
                    s += 0.1
                if j == same_tok_j:
                    s += 0.4
                elif j != i:
                    sim = embedding_similarity(tokens, i, j, tokenizer)
                    if sim > 0.6:
                        s += 0.2 * sim
                if j == same_role_j:
                    s += 0.3
                if parallel_j is not None and j == parallel_j:
                    s += 0.25
                if head is not None and j == head and is_content[i] > 0:
                    s += 1.2 if after_prep[i] > 0 else 0.4
            scores[i, j] = s

    scores = apply_causal_mask(scores)
    matrix = make_row_stochastic(scores)
    return tokens, matrix
