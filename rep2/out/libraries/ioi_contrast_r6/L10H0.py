def predict_attention_map(sentence: str, tokenizer):
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    if n == 0:
        return tokens, np.zeros((0, 0))

    doc = spacy_parse(sentence)
    fwd = align_tokens_to_spacy(sentence, tokens, tokenizer)

    # Coarse POS per model token and name-likeness (first token excluded)
    pos = ["X"] * n
    is_name = [False] * n
    for ti, sids in enumerate(fwd):
        for s in sids:
            if s < len(doc):
                if pos[ti] == "X":
                    pos[ti] = doc[s].pos_
                if doc[s].pos_ == "PROPN" or doc[s].ent_type_ == "PERSON":
                    is_name[ti] = True
    is_name[0] = False
    names = [ti for ti in range(1, n) if is_name[ti]]

    # rep_before[i]: an entity has already been re-mentioned before token i
    # (a second clause with a repeated subject has started)
    rep_before = [False] * n
    seen = set()
    second = False
    for i in range(n):
        rep_before[i] = second
        if is_name[i]:
            if tokens[i] in seen:
                second = True
            seen.add(tokens[i])

    PREDICATE_POS = {"VERB", "AUX", "ADP", "PART"}

    M = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        row = np.zeros(n)
        if i == 0:
            row[0] = 1.0
            M[i] = row
            continue

        prior = [j for j in names if j < i]

        if is_name[i]:
            # Entity tokens: mostly the first token, a little on previous/self
            row[0] = 0.85
            row[i - 1] += 0.10
            row[i] += 0.05
        elif not prior:
            row[0] = 0.90
            row[i - 1] += 0.10
        else:
            # Boundary-like positions (punctuation, or predicate words after a
            # re-mentioned subject) pull some mass onto earlier entities.
            if pos[i] == "PUNCT" or (rep_before[i] and pos[i] in PREDICATE_POS):
                name_share = 0.42
            else:
                name_share = 0.06
            prev_share = 0.04

            # Earlier entity occurrences; in a re-mentioned clause the repeated
            # subject occurrences count half.
            subj_tok = tokens[prior[-1]]
            weights = {}
            for j in prior:
                w = 1.0
                if rep_before[i] and tokens[j] == subj_tok:
                    w = 0.5
                weights[j] = w
            z = sum(weights.values())

            row[0] = 1.0 - name_share - prev_share
            for j, w in weights.items():
                row[j] += name_share * w / z
            row[i - 1] += prev_share

        M[i] = row

    M = apply_causal_mask(M)
    return tokens, make_row_stochastic(M)
