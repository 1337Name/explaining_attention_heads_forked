def predict_attention_map(sentence: str, tokenizer):
    from collections import Counter
    import string

    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    if n == 0:
        return tokens, np.zeros((0, 0))

    doc = spacy_parse(sentence)
    aligned = align_tokens_to_spacy(sentence, tokens, tokenizer)

    # Token-level features: name-likeness, punctuation, and a key per name
    is_name = [False] * n
    is_punct = [False] * n
    name_key = [None] * n
    for i, sids in enumerate(aligned):
        if i == 0:
            continue
        surface = tokens[i].replace("\u0120", "").replace("\u010a", "").strip()
        if surface and all(c in string.punctuation for c in surface):
            is_punct[i] = True
        for s in sids:
            w = doc[s]
            if w.is_punct:
                is_punct[i] = True
            if w.pos_ == "PROPN" or w.ent_type_ == "PERSON":
                is_name[i] = True
                name_key[i] = w.text.lower()
                break

    # How often each name is mentioned: once-mentioned names are the
    # "non-repeated" entity and get more attention than repeated ones.
    name_counts = Counter(name_key[j] for j in range(1, n) if is_name[j])

    M = np.zeros((n, n), dtype=np.float64)
    M[0, 0] = 1.0

    for i in range(1, n):
        # Attention-sink strength depends on token type
        if is_name[i]:
            sink = 0.80
        elif is_punct[i]:
            sink = 0.55
        else:
            sink = 0.90
        rest = 1.0 - sink

        # Earlier name tokens (excluding the sink position)
        cands = [j for j in range(1, i) if is_name[j]]
        if cands:
            name_mass = 0.70 * rest
            local_mass = rest - name_mass

            w = np.array(
                [1.0 if name_counts[name_key[j]] == 1 else 0.5 for j in cands],
                dtype=np.float64,
            )
            w /= w.sum()
            for j, wj in zip(cands, w):
                M[i, j] += name_mass * wj

            # Remaining mass: local, previous-token component
            M[i, i - 1] += local_mass
            M[i, 0] += sink
        else:
            # No earlier names: everything not local goes to the sink
            M[i, 0] += sink
            M[i, i - 1] += rest

    M = apply_causal_mask(M)
    M = make_row_stochastic(M)
    return tokens, M
