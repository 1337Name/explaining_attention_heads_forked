def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    doc = spacy_parse(sentence)
    al = align_tokens_to_spacy(sentence, tokens, tokenizer)
    spacy_to_tok = align_spacy_to_tokens(sentence, tokens, tokenizer)

    pos = []
    for sids in al:
        pos.append(doc[sids[0]].pos_ if sids else "X")

    # NEW: syntactic link targets. Verbs/auxiliaries link to their subject;
    # non-nominal words link to their syntactic head.
    links = [set() for _ in range(n)]
    for i in range(n):
        if not al[i]:
            continue
        w = doc[al[i][0]]
        targets = []
        if w.pos_ in ("VERB", "AUX"):
            targets += [c for c in w.children if c.dep_ in ("nsubj", "nsubjpass")]
        if w.pos_ not in ("NOUN", "PROPN") and w.head.i != w.i:
            targets.append(w.head)
        for t in targets:
            for jj in spacy_to_tok[t.i]:
                if jj <= i:
                    links[i].add(jj)

    M = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(i + 1):
            s = 0.02  # diffuse causal baseline
            # attention sink on the first token
            if j == 0:
                s += 0.3
            # self and previous-token attention
            if j == i:
                s += 0.1
            if j == i - 1:
                s += 0.15
            # verbs / pronouns / adjectives look back for nouns or pronouns (antecedents)
            if pos[i] in ("VERB", "AUX", "PRON", "ADJ", "ADP") and pos[j] in ("NOUN", "PROPN", "PRON"):
                s += 0.15 / (1.0 + (i - j) / 5.0)
            # nouns look back to a nearby modifier (adjective / determiner-like)
            if pos[i] in ("NOUN", "PROPN") and pos[j] in ("ADJ", "NUM") and (i - j) <= 3:
                s += 0.2
            # lexical / morphological relatives
            if j != i:
                sim = embedding_similarity(tokens, i, j, tokenizer)
                if sim > 0.5:
                    s += 0.1 * sim

            # NEW special case: syntactic subject/head link
            if links[i]:
                if j in links[i]:
                    s += 0.35
                if j == 0:
                    # weaken the sink where a syntactic target exists
                    s -= 0.15

            M[i, j] = s

    M = apply_causal_mask(M)
    M = make_row_stochastic(M)
    return tokens, M
