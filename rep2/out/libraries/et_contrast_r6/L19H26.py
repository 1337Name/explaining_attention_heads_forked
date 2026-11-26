def predict_attention_map(sentence: str, tokenizer):
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    M = np.zeros((n, n))
    if n == 0:
        return tokens, M
    M[0, 0] = 1.0  # first token attends to itself

    doc = spacy_parse(sentence)
    al = align_tokens_to_spacy(sentence, tokens, tokenizer)
    inv = align_spacy_to_tokens(sentence, tokens, tokenizer)  # spaCy idx -> model token idxs

    # spaCy token index per model token (first overlapping word, if any)
    sp_idx = [sids[0] if sids else None for sids in al]

    for i in range(1, n):
        sink, self_w, spread = 0.85, 0.05, 0.10
        link_j, link_w = None, 0.0

        k = sp_idx[i]
        if k is not None and k < len(doc):
            tok = doc[k]
            # Copular / auxiliary tokens (the "be" family) bind to their subject:
            # the subject is the nearest earlier model token covering an nsubj child.
            is_copula = tok.pos_ == "AUX" or tok.lemma_.lower() == "be"
            if is_copula:
                subjects = [c for c in tok.children if c.dep_ in ("nsubj", "nsubjpass")]
                cands = []
                for s in subjects:
                    cands += [j for j in inv[s.i] if j < i]
                if cands:
                    link_j = max(cands)
                    link_w = 0.40

        if link_j is not None:
            # Redistribute: most mass stays on the sink, a chunk goes to the subject.
            M[i, 0] += 0.45
            M[i, link_j] += link_w
            M[i, i] += self_w
            spread = 0.10
        else:
            M[i, 0] += sink
            M[i, i] += self_w

        # Diffuse faint spread over earlier non-BOS tokens
        if i > 1:
            M[i, 1:i] += spread / (i - 1)
        else:
            M[i, 0] += spread

    M = apply_causal_mask(M)
    M = make_row_stochastic(M)
    return tokens, M
