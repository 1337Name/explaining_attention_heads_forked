def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    doc = spacy_parse(sentence)
    aligned = align_tokens_to_spacy(sentence, tokens, tokenizer)

    clean = [t.replace("\u0120", "").strip().lower() for t in tokens]

    # Per-token linguistic properties (from the first spaCy token each model token overlaps)
    is_name = np.zeros(n, dtype=bool)
    is_predicate = np.zeros(n, dtype=bool)  # verbal or prepositional head-like token
    for i, sids in enumerate(aligned):
        if i == 0 or not sids:
            continue
        valid = [k for k in sids if k < len(doc)]
        if not valid:
            continue
        if any(doc[k].pos_ == "PROPN" for k in valid):
            is_name[i] = True
        k = valid[0]
        if doc[k].pos_ == "VERB" or doc[k].dep_ == "prep":
            is_predicate[i] = True

    # First clause boundary: first punctuation-only token after position 0
    boundary = n
    for i in range(1, n):
        if clean[i] and not any(ch.isalnum() for ch in clean[i]):
            boundary = i
            break

    M = np.zeros((n, n), dtype=np.float64)
    M[0, 0] = 1.0

    for i in range(1, n):
        prefix_names = [j for j in range(1, i + 1) if is_name[j]]

        # Name tokens and the no-name default: attention sink on the first token
        if is_name[i] or not prefix_names:
            M[i, 0] += 0.93
            M[i, i] += 0.07
            continue

        if i == boundary:
            # Clause boundary: mostly the sink, some weight on names seen so far
            M[i, 0] += 0.65
            w = 0.35 / len(prefix_names)
            for j in prefix_names:
                M[i, j] += w
            continue

        subj = prefix_names[-1]
        subj_text = clean[subj]
        earlier = prefix_names[:-1]
        repeated = any(clean[j] == subj_text for j in earlier)

        other = [j for j in earlier if clean[j] != subj_text]
        same = [j for j in earlier if clean[j] == subj_text]

        # Name attention only once the subject identity has been repeated,
        # and only at predicate-like tokens (where the second name is produced)
        if repeated and other and is_predicate[i]:
            M[i, 0] += 0.50
            w_other = 0.35 / len(other)
            for j in other:
                M[i, j] += w_other
            if same:
                w_same = 0.10 / len(same)
                for j in same:
                    M[i, j] += w_same
            else:
                M[i, 0] += 0.10
            M[i, i] += 0.05
        else:
            M[i, 0] += 0.95
            M[i, i] += 0.05

    M = apply_causal_mask(M)
    M = make_row_stochastic(M)
    return tokens, M
