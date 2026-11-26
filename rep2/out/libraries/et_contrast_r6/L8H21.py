def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    if n == 0:
        return tokens, np.zeros((0, 0))

    words = [t.lstrip("\u2581") for t in tokens]
    doc = spacy_parse(sentence)
    al = align_tokens_to_spacy(sentence, tokens, tokenizer)

    # Syntactic/lexical flags per model token
    is_subj = np.zeros(n, dtype=bool)
    is_punct = np.zeros(n, dtype=bool)
    content = np.full(n, 0.2)  # content weight: nouns > verbs > function words
    for i in range(n):
        for k in al[i]:
            w = doc[k]
            if w.dep_ in ("nsubj", "nsubjpass") and w.pos_ in ("NOUN", "PROPN"):
                is_subj[i] = True
            if w.pos_ in ("NOUN", "PROPN"):
                content[i] = max(content[i], 1.0)
            elif w.pos_ in ("VERB", "AUX"):
                content[i] = max(content[i], 0.7)
        if words[i] in (",", ".", ";", "!", "?"):
            is_punct[i] = True

    # Clause start: index just after the most recent punctuation
    clause_start = np.zeros(n, dtype=int)
    last_p = -1
    for i in range(n):
        clause_start[i] = last_p + 1
        if is_punct[i]:
            last_p = i

    def is_cap(i):
        w = words[i]
        return len(w) > 0 and w.isalpha() and w[0].isupper()

    # Label-like token: capitalized word directly after another capitalized word
    is_label = np.zeros(n, dtype=bool)
    for i in range(2, n):
        if is_cap(i) and is_cap(i - 1):
            is_label[i] = True

    # Final segment (after the last sentence-final period, or whole sentence)
    periods = [i for i in range(n) if words[i] == "."]
    final_start = (periods[-1] + 1) if periods else 0

    # Query referent: the label-like token in the final segment
    query_ref = None
    for i in range(final_start, n):
        if is_label[i]:
            query_ref = i

    # Position-dependent sink: strong near the start, weaker later in the text
    def base_sink(i):
        return 0.4 + 0.55 * np.exp(-i / 15.0)

    M = np.zeros((n, n), dtype=np.float64)
    M[0, 0] = 1.0
    for i in range(1, n):
        if is_label[i]:
            # Label tokens: reduced sink; mass goes to the lowercase content and
            # subject of the current clause (capitalized tokens are skipped).
            label_sink = 0.45 * base_sink(i)
            clause_mass, prev_w, diffuse = 0.5, 0.02, 0.05
            M[i, 0] += label_sink
            M[i, 1:i + 1] += diffuse / i
            M[i, i - 1] += prev_w
            lo = max(1, clause_start[i])
            idx = [j for j in range(lo, i) if not is_cap(j)]
            if idx:
                w = np.array([0.2 + content[j] * (1.0 + 2.0 * is_subj[j]) for j in idx])
                w = w / w.sum()
                for j, wj in zip(idx, w):
                    M[i, j] += clause_mass * wj
            else:
                M[i, 0] += clause_mass
        else:
            # Ordinary tokens: mostly sink, small diffuse/previous-token mass,
            # and a little toward the nearest subject in the current clause.
            subj = None
            for j in range(i - 1, clause_start[i] - 1, -1):
                if is_subj[j]:
                    subj = j
                    break
            prev_w, subj_w, diffuse = 0.05, 0.03, 0.25
            M[i, 0] += base_sink(i)
            M[i, 1:i + 1] += diffuse / i
            M[i, i - 1] += prev_w
            if subj is not None and subj != i:
                M[i, subj] += subj_w

        # Tokens a little past the queried referent attend back to it
        if query_ref is not None and i >= final_start and i >= query_ref + 2:
            M[i, query_ref] += 0.15

    M = apply_causal_mask(M)
    return tokens, make_row_stochastic(M)
