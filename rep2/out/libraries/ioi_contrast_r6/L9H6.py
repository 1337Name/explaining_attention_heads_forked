def predict_attention_map(sentence: str, tokenizer):
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    doc = _get_nlp()(sentence)
    aligned = align_tokens_to_spacy(sentence, tokens, tokenizer)

    # Coarse POS per model token
    pos = []
    for sids in aligned:
        pos.append(doc[sids[0]].pos_ if sids else "")

    # Name detection: proper nouns or capitalized alphabetic words (not first token)
    is_name = []
    for i, t in enumerate(tokens):
        word = t.lstrip("\u0120")
        cap = t.startswith("\u0120") and word[:1].isupper()
        is_name.append(i > 0 and (pos[i] == "PROPN" or cap) and word.isalpha())
    key = [t.lstrip("\u0120").lower() for t in tokens]

    # Occurrence count of each name in the sentence
    counts = {}
    for j in range(n):
        if is_name[j]:
            counts[key[j]] = counts.get(key[j], 0) + 1

    # Repeated-name positions: a name whose key already occurred earlier
    seen = set()
    rep_pos = []
    for j in range(n):
        if is_name[j]:
            if key[j] in seen:
                rep_pos.append(j)
            seen.add(key[j])

    # Transfer verb: last verb after the first repeat, before the answer slot
    transfer = None
    if rep_pos:
        r0 = rep_pos[0]
        later_verbs = [j for j in range(r0 + 1, n - 1) if pos[j] == "VERB"]
        if later_verbs:
            transfer = later_verbs[-1]

    M = np.zeros((n, n), dtype=np.float64)
    M[0, 0] = 1.0
    for i in range(1, n):
        if is_name[i]:
            M[i, 0] = 0.9
            M[i, i] += 0.1
            continue

        prior_names = [j for j in range(i) if is_name[j]]
        prior_reps = [r for r in rep_pos if r < i]

        if not prior_reps:
            # Before any repeated name: sentence start, except conjunctions and
            # punctuation that join/separate earlier names
            if pos[i] == "PUNCT" and prior_names:
                # Split between the first token and earlier names; later
                # mentions (closer in position) get proportionally more weight.
                M[i, 0] = 0.5
                total_w = sum(j + 1 for j in prior_names)
                for j in prior_names:
                    M[i, j] += 0.5 * (j + 1) / total_w
            elif pos[i] == "CCONJ" and prior_names:
                M[i, 0] = 0.85
                for j in prior_names:
                    M[i, j] += 0.15 / len(prior_names)
            else:
                M[i, 0] = 0.95
                M[i, i] += 0.05
            continue

        # After the repeated name
        if i == n - 1 or i == transfer:
            # Answer-predicting positions: mostly the non-repeated (singleton)
            # name, some repeated names, some first token
            singles = [j for j in prior_names if counts[key[j]] == 1]
            reps = [j for j in prior_names if counts[key[j]] > 1]
            if i == n - 1:
                w_s, w_r, w_f = 0.65, 0.12, 0.23
            else:
                # Transfer verb: singleton is strongest on average, but the
                # repeated subject and the first token also receive substantial mass
                w_s, w_r, w_f = 0.45, 0.25, 0.30
            if not singles:
                w_f += w_s
                w_s = 0.0
            if not reps:
                w_f += w_r
                w_r = 0.0
            M[i, 0] += w_f
            for j in singles:
                M[i, j] += w_s / len(singles)
            for j in reps:
                M[i, j] += w_r / len(reps)
        elif transfer is not None and i > transfer:
            # Content after the transfer verb: sentence start
            M[i, 0] = 0.95
            M[i, i] += 0.05
        else:
            # Between the repeated subject and the transfer verb
            M[i, 0] = 0.9
            M[i, i] += 0.1

    M = apply_causal_mask(M)
    return tokens, make_row_stochastic(M)
