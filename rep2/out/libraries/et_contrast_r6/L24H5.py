def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    if n == 0:
        return tokens, np.zeros((0, 0))

    clean = [t.replace("\u2581", "").lower() for t in tokens]
    doc = spacy_parse(sentence)
    align = align_tokens_to_spacy(sentence, tokens, tokenizer)
    pos = [doc[sids[0]].pos_ if sids else "X" for sids in align]

    # Slot-filling / function-like tokens that run an induction-style lookup
    RELATIONAL = {"AUX", "ADP", "VERB"}
    # Tokens that are poor lookup targets (function-like material)
    NON_TARGET = {"AUX", "ADP", "VERB", "PUNCT", "DET", "PRON",
                  "CCONJ", "SCONJ", "PART", "SPACE"}
    CONTENT = {"NOUN", "ADJ", "NUM"}
    ENTITY = {"NOUN", "PROPN"}

    S = np.zeros((n, n), dtype=np.float64)

    for i in range(n):
        row = np.zeros(n, dtype=np.float64)
        p = pos[i]

        # 1) Induction. A relational token looks at the token that followed an
        #    earlier copy of itself (exact match, strong). If there is no exact
        #    copy, it looks at tokens that followed any earlier relational
        #    token (weaker, class-level match). Recency adds a mild preference
        #    for later positions. Unmatched rows keep mass on BOS.
        exact, klass = {}, {}
        if p in RELATIONAL and clean[i]:
            for j in range(1, i):
                if pos[j] in NON_TARGET:
                    continue
                rec = 1.0 + 0.05 * j
                if clean[j - 1] == clean[i]:
                    exact[j] = rec
                elif pos[j - 1] in RELATIONAL:
                    klass[j] = rec

        if exact:
            tot = sum(exact.values())
            for j, w in exact.items():
                row[j] += 0.7 * w / tot
            if klass:
                tot_k = sum(klass.values())
                for j, w in klass.items():
                    row[j] += 0.1 * w / tot_k
            bos = 0.2
        elif klass:
            tot_k = sum(klass.values())
            for j, w in klass.items():
                row[j] += 0.45 * w / tot_k
            bos = 0.5
        else:
            # Default attention sink on BOS; punctuation sinks a bit less
            bos = 0.7 if p == "PUNCT" else 0.85
        row[0] += bos

        # 2) Content repetition: content words weakly attend to earlier identical
        #    tokens. Proper nouns and punctuation do not use this rule.
        if clean[i] and p in CONTENT:
            same = [j for j in range(i) if clean[j] == clean[i]]
            if same:
                for j in same:
                    row[j] += 0.1 / len(same)

        # 3) Weak local bias to the previous token
        if i > 0:
            row[i - 1] += 0.05

        # 4) Late-sentence tokens look up earlier entity nouns
        if i >= n - 4:
            ents = [j for j in range(i) if pos[j] in ENTITY]
            if ents:
                ws = np.array([1.0 + 0.05 * j for j in ents])
                ws = ws / ws.sum()
                for w, j in zip(ws, ents):
                    row[j] += 0.6 * w

        S[i] = row

    S = apply_causal_mask(S)
    S = make_row_stochastic(S)
    return tokens, S
