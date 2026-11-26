def predict_attention_map(sentence, tokenizer):
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    if n == 0:
        return tokens, np.zeros((0, 0))

    clean = [t.lstrip("\u2581").lower() for t in tokens]
    raw = [t.lstrip("\u2581") for t in tokens]

    doc = spacy_parse(sentence)
    align = align_tokens_to_spacy(sentence, tokens, tokenizer)
    pos = [doc[sids[0]].pos_ if sids else "X" for sids in align]

    def subject_of(j):
        """Subject of the clause containing token j."""
        v = None
        for idx in range(j, 0, -1):
            if pos[idx] == "PUNCT" and idx != j:
                return None
            if pos[idx] in ("AUX", "VERB"):
                v = idx
                break
        if v is None:
            return None
        for idx in range(v - 1, 0, -1):
            if pos[idx] == "PUNCT":
                return None
            if pos[idx] in ("NOUN", "PROPN"):
                return idx
        return None

    def is_name_like(i):
        r = raw[i]
        return len(r) > 0 and r[0].isupper()

    noun_idx = [k for k in range(1, n) if pos[k] in ("NOUN", "PROPN")]

    M = np.zeros((n, n))
    M[0, 0] = 1.0

    # Generalized baseline: a strong but not saturated sink on the first token.
    # The remaining mass (~0.25 at most) is spread over general cues:
    # the previous token, recency-weighted earlier nouns, the clause subject
    # for verbs/auxiliaries, repeated token identity, and name-like self-attention.
    for i in range(1, n):
        others = {}

        def add(j, w):
            if j >= 1:
                others[j] = others.get(j, 0.0) + w

        # Previous-token component
        add(i - 1, 0.04)

        # Verbs/auxiliaries look back at their clause subject
        if pos[i] in ("AUX", "VERB"):
            s = subject_of(i)
            if s is not None:
                add(s, 0.05)

        # Earlier nouns: recency-decayed (most recent noun gets most mass)
        prev_nouns = [j for j in noun_idx if j < i]
        if prev_nouns and pos[i] != "PUNCT":
            rev = list(reversed(prev_nouns))
            ws = [0.5 ** k for k in range(len(rev))]
            tot = sum(ws)
            for j, w in zip(rev, ws):
                add(j, 0.08 * w / tot)

        # Repetition: most recent earlier occurrence of the same token identity
        if pos[i] != "PUNCT":
            for j in range(i - 1, 0, -1):
                if clean[j] == clean[i]:
                    bonus = 0.04
                    if j >= 1 and clean[j - 1] == clean[i - 1]:
                        bonus = 0.07
                    add(j, bonus)
                    break

        # Name-like tokens keep a small self-attention component
        if is_name_like(i):
            add(i, 0.03)

        total = sum(others.values())
        scale = min(1.0, 0.25 / total) if total > 0 else 0.0
        for j, w in others.items():
            M[i, j] += w * scale
        M[i, 0] = 1.0 - sum(M[i, j] for j in range(1, n))

    # Retrieval: the final query looks for the earlier clause whose label
    # matches the label preceding the query's last two tokens, and attends
    # to that clause's subject.
    if n >= 4:
        q = n - 1
        k = n - 3
        targets = []
        if k >= 2:
            for j in range(2, k - 1):
                if clean[j] == clean[k] and clean[j - 1] == clean[k - 1]:
                    s = subject_of(j)
                    if s is not None:
                        targets.append(s)

        if targets:
            M[q, :] = 0.0
            M[q, 0] = 0.45
            M[q, q - 1] += 0.05
            for t in targets:
                M[q, t] += 0.5 / len(targets)

    M = apply_causal_mask(M)
    M = make_row_stochastic(M)
    return tokens, M
