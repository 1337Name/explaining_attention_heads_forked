def predict_attention_map(sentence: str, tokenizer):
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    doc = spacy_parse(sentence)
    al = align_tokens_to_spacy(sentence, tokens, tokenizer)

    # Part-of-speech per model token (first overlapping spaCy token)
    pos = []
    for sids in al:
        ps = [doc[k].pos_ for k in sids]
        pos.append(ps[0] if ps else "X")

    clean = [t.replace("\u0120", "").strip().lower() for t in tokens]

    # Names: proper nouns (or capitalised space-prefixed words), not sentence-initial
    is_name = []
    for i in range(n):
        cap = (tokens[i].startswith("\u0120") and clean[i][:1].isalpha()
               and tokens[i][1:2].isupper())
        is_name.append(i > 0 and (pos[i] == "PROPN" or cap))

    is_verb = [pos[i] == "VERB" for i in range(n)]
    is_to = [clean[i] == "to" for i in range(n)]
    is_conj = [pos[i] == "CCONJ" for i in range(n)]
    # Clause-boundary punctuation (any non-alphanumeric token, excluding the first token)
    is_boundary = [i > 0 and clean[i] != "" and not clean[i].isalnum() for i in range(n)]

    def anchor_before(i):
        # Most recent name that re-mentions an earlier token (the repeated subject)
        best = None
        for j in range(i):
            if is_name[j] and clean[j] in clean[:j]:
                best = j
        return best

    def mentions_before(i, word):
        return sum(1 for t in range(i) if clean[t] == word)

    M = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        if i == 0:
            M[0, 0] = 1.0
            continue

        prev_names = [j for j in range(i) if is_name[j]]
        anc = anchor_before(i)
        retrieval_verb = (is_verb[i] or is_to[i]) and anc is not None and (i - anc) >= 3
        retrieval = bool(prev_names) and (is_boundary[i] or retrieval_verb)

        if retrieval:
            # Retrieve the non-repeated entity: names mentioned once so far get
            # the weight, names that were re-mentioned (the subject) are nearly suppressed.
            sink = 0.2
            rest = 1.0 - sink
            w = np.zeros(len(prev_names))
            for k, j in enumerate(prev_names):
                w[k] = 0.05 if mentions_before(i, clean[j]) >= 2 else 1.0
            w = w / w.sum() * rest
            M[i, 0] += sink
            for k, j in enumerate(prev_names):
                M[i, j] += w[k]
        elif is_conj[i] and is_name[i - 1]:
            # Conjunction right after a name: split between sentence start and that name
            M[i, 0] += 0.5
            M[i, i - 1] += 0.45
            M[i, i] += 0.03
        else:
            # Default: dominant attention to the first token, small local spread
            M[i, 0] += 0.80
            M[i, i] += 0.08
            if i - 1 > 0:
                M[i, i - 1] += 0.04

    M = apply_causal_mask(M)
    M = make_row_stochastic(M)
    return tokens, M
