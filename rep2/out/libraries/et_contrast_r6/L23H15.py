def predict_attention_map(sentence: str, tokenizer):
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    clean = [t.lstrip("\u2581").lower() for t in tokens]
    raw = [t.lstrip("\u2581") for t in tokens]

    # Coarse part-of-speech and dependency info per model token.
    doc = spacy_parse(sentence)
    align = align_tokens_to_spacy(sentence, tokens, tokenizer)
    pos = [doc[sids[0]].pos_ if sids else "X" for sids in align]
    s2t = align_spacy_to_tokens(sentence, tokens, tokenizer)

    # Clause subjects (syntactic heads of nsubj relations), as model-token indices.
    # Object-of-preposition labels such as "Box D" are not subjects, so they are excluded.
    subj_tok = set()
    for k, w in enumerate(doc):
        if w.dep_ in ("nsubj", "nsubjpass") and w.pos_ in ("NOUN", "PROPN", "PRON"):
            for ti in s2t[k]:
                subj_tok.add(ti)

    # Label-like tokens: alphanumeric, capitalized, not sentence-initial.
    def label_like(j):
        w = raw[j]
        return j >= 2 and w[:1].isupper() and w.isalnum()

    labels = [j for j in range(n) if label_like(j)]

    # Recency-decayed split of `total` mass over positions (most recent first).
    def recency(js, total):
        js = sorted(js, reverse=True)
        if not js or total <= 0:
            return {}
        ws = [0.6 ** r for r in range(len(js))]
        s = sum(ws)
        return {j: total * w / s for j, w in zip(js, ws)}

    share_by_pos = {"ADP": 0.30, "AUX": 0.20, "VERB": 0.15}
    bos_by_pos = {"DET": 0.72, "PUNCT": 0.80}
    self_w_by_pos = {"PUNCT": 0.03, "DET": 0.02}
    # Determiners and punctuation hand mass to the most recent clause subject.
    subj_share = {"DET": 0.14, "PUNCT": 0.05}

    M = np.zeros((n, n), dtype=np.float64)
    M[0, 0] = 1.0

    for i in range(1, n):
        row = {}
        share = share_by_pos.get(pos[i], 0.0)
        prior_labels = [j for j in labels if j < i - 1]
        subjects_before = [j for j in range(1, i - 1) if j in subj_tok]
        sw = self_w_by_pos.get(pos[i], 0.02)

        matches = [j for j in range(1, i - 1) if clean[j] == clean[i] and j + 1 < i]
        if pos[i] == "ADP" and matches:
            # Induction: a repeated template word attends to what followed its
            # earlier occurrence, weighted toward recent ones.
            row[0] = 0.3
            total = float(sum(matches))
            for j in matches:
                row[j + 1] = row.get(j + 1, 0.0) + 0.45 * (j / total)
            for j, w in recency(prior_labels, 0.15).items():
                row[j] = row.get(j, 0.0) + w
        else:
            bos = bos_by_pos.get(pos[i], 0.92)
            extra = {}
            if share > 0 and prior_labels:
                bos = 0.8 - share
                for j, w in recency(prior_labels, share).items():
                    extra[j] = extra.get(j, 0.0) + w
            if pos[i] in subj_share and subjects_before:
                j = max(subjects_before)
                extra[j] = extra.get(j, 0.0) + subj_share[pos[i]]
            row[0] = bos
            for j, w in extra.items():
                row[j] = row.get(j, 0.0) + w

        row[i] = row.get(i, 0.0) + sw
        row[i - 1] = row.get(i - 1, 0.0) + sw
        for j, w in row.items():
            M[i, j] += w

    # Final query: attend to the subject of the clause bound to the repeated
    # label, and spread a smaller share over the other clause subjects.
    q = n - 1
    if n >= 4:
        found = None
        for k in range(q - 1, max(q - 4, 1), -1):
            prev_occ = [m for m in range(1, k - 1) if clean[m] == clean[k]]
            if prev_occ:
                found = (k, prev_occ[-1])
                break

        if found is not None:
            _, m = found
            v = None
            for s in range(m - 1, 0, -1):
                if pos[s] in ("AUX", "VERB"):
                    v = s
                    break
            if v is not None and v - 1 >= 1:
                noun = v - 1
                subjects = [s - 1 for s in range(1, q)
                            if pos[s] == "AUX" and pos[s - 1] in ("NOUN", "PROPN", "PRON")
                            and s - 1 != noun]
                M[q, :] = 0.0
                M[q, 0] = 0.3
                M[q, noun] = 0.35
                for j, w in recency(subjects, 0.15).items():
                    M[q, j] += w
                M[q, q] += 0.03
                M[q, q - 1] += 0.03

    M = apply_causal_mask(M)
    M = make_row_stochastic(M)
    return tokens, M
