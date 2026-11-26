def predict_attention_map(sentence: str, tokenizer):
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    if n == 0:
        return tokens, np.zeros((0, 0))

    doc = spacy_parse(sentence)
    # model token indices covering each spaCy token
    sp2tok = align_spacy_to_tokens(sentence, tokens, tokenizer)
    # spaCy token indices covering each model token
    tok2sp = align_tokens_to_spacy(sentence, tokens, tokenizer)

    M = np.zeros((n, n), dtype=np.float64)
    syn_deps = {"amod", "det", "poss", "compound", "nummod", "advmod", "neg"}
    sent_starts = [i for i, w in enumerate(doc) if w.is_sent_start or i == 0]

    # NEW: rows that received any syntactic / sentence-start structure
    linked = np.zeros(n, dtype=bool)

    for i in range(n):
        # attention sink on the first token
        M[i, 0] += 3.0
        # self and previous-token components
        M[i, i] += 1.0
        if i - 1 >= 0:
            M[i, i - 1] += 0.4

        # syntactic: modifiers / determiners attend to their head word
        sp_ids = tok2sp[i] if i < len(tok2sp) else []
        for k in sp_ids:
            w = doc[k]
            if w.dep_ in syn_deps and w.head.i != w.i:
                head_tok_idx = sp2tok[w.head.i] if w.head.i < len(sp2tok) else []
                cands = [j for j in head_tok_idx if j <= i and j != i]
                if cands:
                    M[i, max(cands)] += 2.0
                    linked[i] = True
            # content words weakly attend to their syntactic head (verbs, nouns)
            elif w.head.i != w.i and w.dep_ in ("nsubj", "dobj", "pobj", "attr"):
                head_tok_idx = sp2tok[w.head.i] if w.head.i < len(sp2tok) else []
                cands = [j for j in head_tok_idx if j <= i and j != i]
                if cands:
                    M[i, max(cands)] += 0.8
                    linked[i] = True

        # sentence-initial tokens and punctuation attend to earlier sentence starts
        if sent_starts:
            prev_starts = [s for s in sent_starts if s < i]
            if prev_starts and tokens[i] in (".", "Ġthe", "ĠThe", "ĠHe", "ĠShe", "ĠSo", "ĠOne"):
                prev_tok_starts = [j for j in range(i)
                                   if any(k in sent_starts for k in tok2sp[j])]
                if prev_tok_starts:
                    M[i, prev_tok_starts[-1]] += 0.6
                    linked[i] = True

    # NEW: unlinked tokens collapse onto the attention sink (first token),
    # with self-attention suppressed; linked rows are left untouched.
    for i in range(1, n):
        if not linked[i]:
            M[i, 0] += 12.0

    M = apply_causal_mask(M)
    M = make_row_stochastic(M)
    return tokens, M
