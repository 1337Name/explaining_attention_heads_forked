def predict_attention_map(sentence: str, tokenizer):
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    if n == 0:
        return tokens, np.zeros((0, 0))

    doc = spacy_parse(sentence)
    align = align_tokens_to_spacy(sentence, tokens, tokenizer)

    # Per-token linguistic flags derived from spaCy (general, not word lists)
    is_name = np.zeros(n, dtype=bool)
    is_conj = np.zeros(n, dtype=bool)
    for i, sids in enumerate(align):
        for s in sids:
            if s < len(doc):
                w = doc[s]
                if w.pos_ == "PROPN" or w.ent_type_ == "PERSON":
                    is_name[i] = True
                if w.pos_ in ("CCONJ", "SCONJ") or w.dep_ == "cc":
                    is_conj[i] = True
    is_name[0] = False

    clean = [t.lstrip("\u0120").strip() for t in tokens]

    M = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        # Dominant attention sink on the first token (stronger than before)
        M[i, 0] += 0.90 if i > 0 else 1.0
        if i == 0:
            continue

        # Weak local and self attention
        M[i, i - 1] += 0.02
        M[i, i] += 0.02

        # Earlier names: small, uniform mass (previously too large on one name)
        prev_names = [j for j in range(1, i) if is_name[j]]
        for j in prev_names:
            M[i, j] += 0.03 / max(len(prev_names), 1) * 2

        # Short-range pull toward a nearby earlier conjunction
        for j in range(max(0, i - 2), i):
            if is_conj[j]:
                M[i, j] += 0.08

        # Repeated token (same surface form, earlier occurrence): small bonus
        if is_name[i]:
            for j in range(1, i):
                if is_name[j] and clean[j] == clean[i]:
                    M[i, j] += 0.03

    M = apply_causal_mask(M)
    return tokens, make_row_stochastic(M)
