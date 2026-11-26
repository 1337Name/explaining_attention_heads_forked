def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    if n == 0:
        return tokens, np.zeros((0, 0), dtype=np.float64)

    words = [t.replace("\u2581", "").lower() for t in tokens]
    punct = [bool(w) and not any(c.isalnum() for c in w) for w in words]

    # Coarse part-of-speech per model token via spaCy alignment
    try:
        doc = spacy_parse(sentence)
        aligned = align_tokens_to_spacy(sentence, tokens, tokenizer)
        pos = [doc[a[0]].pos_ if a else "X" for a in aligned]
    except Exception:
        pos = ["X"] * n

    # Clause and sentence segmentation from punctuation
    clause_id, sent_id = [0] * n, [0] * n
    clause_start = {0: 0}
    c = s = 0
    for i, w in enumerate(words):
        clause_id[i] = c
        sent_id[i] = s
        if w in (",", ";", ":", ".", "!", "?"):
            c += 1
            clause_start[c] = i + 1
        if w in (".", "!", "?"):
            s += 1
    last_sent = sent_id[-1]

    # Head entity of each clause = first noun/proper noun in it
    head = {}
    for i in range(n):
        if not punct[i] and pos[i] in ("NOUN", "PROPN"):
            head.setdefault(clause_id[i], i)

    def bigram_matches(k, before):
        if k < 1 or punct[k]:
            return []
        return [j for j in range(1, before)
                if words[j] == words[k] and words[j - 1] == words[k - 1]]

    M = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        in_last = sent_id[i] == last_sent
        if punct[i]:
            bos = 0.93
        elif not in_last:
            bos = 0.85
        else:
            bos = 0.5

        # Induction-style copying in the query sentence: a token whose word
        # appeared earlier attends to the token that followed that earlier
        # occurrence (the continuation of the earlier pattern).
        ind_targets = []
        if not punct[i] and in_last and i >= 2:
            for k in range(0, i - 1):
                if sent_id[k] == last_sent and words[k] == words[i] and not punct[k]:
                    j = k + 1
                    if j < i:
                        ind_targets.append(j)

        # Retrieval: a recent token matching an earlier bigram pulls mass
        # toward the head of that earlier clause.
        retr = {}
        if not punct[i] and in_last:
            for k in range(i - 2, -1, -1):
                if sent_id[k] != last_sent:
                    break
                kb = bigram_matches(k, k)
                if kb:
                    heads = [head[clause_id[j]] for j in kb if clause_id[j] in head]
                    if heads:
                        for h in heads:
                            retr[h] = retr.get(h, 0.0) + 0.35 / len(heads)
                    break

        ind_mass = 0.0
        if ind_targets:
            ind_mass = 0.3
        if retr or ind_targets:
            bos = min(bos, 0.35) if in_last and not punct[i] else bos

        for h, w in retr.items():
            M[i, h] += w
        if ind_targets:
            for j in ind_targets:
                M[i, j] += ind_mass / len(ind_targets)
        M[i, 0] += bos

        # Diffuse remainder: spread over earlier content tokens, favouring
        # the same part of speech and (in the query sentence) earlier copies
        # of the same word.
        diffuse = max(0.0, 1.0 - bos - sum(retr.values()) - ind_mass)
        if diffuse > 0:
            targets = [j for j in range(i) if not punct[j]]
            if targets:
                copy_boost = 4.0 if in_last else 1.5
                w = np.array([
                    (1.0 if pos[j] == pos[i] else 0.3)
                    * (copy_boost if words[j] == words[i] else 1.0)
                    for j in targets
                ])
                w = w / w.sum()
                for j, wj in zip(targets, w):
                    M[i, j] += diffuse * wj
            else:
                M[i, 0] += diffuse

    M = apply_causal_mask(M)
    M = make_row_stochastic(M)
    return tokens, M
