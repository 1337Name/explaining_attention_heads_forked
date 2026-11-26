def predict_attention_map(sentence: str, tokenizer):
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)

    doc = spacy_parse(sentence)
    aligned = align_tokens_to_spacy(sentence, tokens, tokenizer)
    # first spaCy token overlapping each model token (-1 if none)
    sp = [sids[0] if sids else -1 for sids in aligned]
    pos = [doc[s].pos_ if s >= 0 else "X" for s in sp]
    dep = [doc[s].dep_ if s >= 0 else "" for s in sp]

    def clean(t):
        return t.lstrip("\u0120").strip()

    def is_punct(t):
        c = clean(t)
        return len(c) == 0 or all(not ch.isalnum() for ch in c)

    is_boundary = [is_punct(t) for t in tokens]
    is_propn = [p == "PROPN" for p in pos]
    is_det = [p == "DET" for p in pos]
    is_nominal = [p in ("NOUN", "PROPN", "ADJ") for p in pos]
    keys = [clean(t).lower() for t in tokens]

    def spacy_to_model(k):
        """First model token covering spaCy token k."""
        for j in range(n):
            if k in aligned[j]:
                return j
        return None

    def head_model_index(i, before):
        """Earliest model token covering the spaCy head of token i, if < before."""
        if sp[i] < 0:
            return None
        h = doc[sp[i]].head.i
        if h == sp[i]:
            return None
        j = spacy_to_model(h)
        return j if (j is not None and j < before) else None

    def coord_index(i, before):
        """For a conjunct, the earlier coordinating conjunction governing it."""
        if sp[i] < 0 or dep[i] != "conj":
            return None
        h = doc[sp[i]].head
        for c in h.children:
            if c.dep_ == "cc" and c.i < sp[i]:
                j = spacy_to_model(c.i)
                if j is not None and j < before:
                    return j
        return None

    def head_is_adp(i):
        """Whether the spaCy head of model token i is an adposition."""
        if sp[i] < 0:
            return False
        h = doc[sp[i]].head
        return h.pos_ == "ADP" and h.i != sp[i]

    def is_subject_of(p, i):
        """Token p is a nominal subject whose spaCy head is token i."""
        if sp[p] < 0 or sp[i] < 0:
            return False
        return dep[p] in ("nsubj", "nsubjpass") and doc[sp[p]].head.i == sp[i]

    M = np.zeros((n, n), dtype=np.float64)

    for i in range(n):
        row = M[i]

        if i == 0:
            row[0] = 1.0
            continue

        last_b = max([j for j in range(i) if is_boundary[j]], default=-1)
        clause_len = i - 1 - last_b
        repeated = (not is_boundary[i]) and any(
            keys[j] == keys[i] and not is_boundary[j] for j in range(i - 1)
        )
        subj_verb = is_subject_of(i - 1, i)
        first_b = next((j for j in range(n) if is_boundary[j]), n)

        # Sink on the first token (weaker for determiners)
        if i < first_b:
            sink = 0.10 + 0.35 * np.exp(-(i - 1) / 2.0) + 0.20 * np.exp(-((i - 2) ** 2) / 0.5)
        else:
            sink = 0.03
        row[0] += sink * (0.5 if is_det[i] else 1.0)

        if is_boundary[i]:
            # Punctuation directly after the opening word attends to it
            if clause_len == 0 and i == 1:
                row[0] += 0.80
            row[i] += 0.35 if clause_len > 0 else 0.05
            idx = list(range(max(last_b + 1, 0), i))
            if idx:
                ws = np.array([np.exp(-(i - 1 - j) / 1.5) for j in idx])
                ws = ws / ws.sum() * 0.55
                for j, w in zip(idx, ws):
                    row[j] += w
            continue

        # Previous-token weight, depending on the role of current and previous token
        prev_is_det = is_det[i - 1]
        if is_det[i]:
            prev_w = 0.85
            head_w = 0.0
            far2 = 0.02
        elif prev_is_det and is_nominal[i]:
            prev_w = 0.45
            head_w = 0.50 if head_is_adp(i) else 0.20
            far2 = 0.12
        elif subj_verb:
            prev_w = 0.35
            head_w = 0.25
            far2 = 0.12
        elif is_boundary[i - 1]:
            prev_w = 0.60
            head_w = 0.25
            far2 = 0.12
        else:
            prev_w = 0.70
            head_w = 0.25
            far2 = 0.12

        # Coordinated conjuncts: the conjunction carries most of the head mass
        cc = coord_index(i, i - 1)
        if cc is not None:
            head_w = 0.10
            row[cc] += 0.40

        row[i] += 0.05 + (0.10 if (is_propn[i] and repeated) else 0.0)
        row[i - 1] += prev_w
        if i >= 2:
            row[i - 2] += far2
        if i >= 3:
            row[i - 3] += 0.04

        # Syntactic head of the current word (earlier only)
        hd = head_model_index(i, i - 1)
        if hd is not None and head_w > 0:
            row[hd] += head_w

        # Nearest earlier clause boundary
        for j in range(i - 1, -1, -1):
            if is_boundary[j]:
                row[j] += 0.35 if subj_verb else 0.12
                break

        # Weak entity tracking: earlier proper nouns share a small mass
        prev_names = [j for j in range(1, i - 1) if is_propn[j]]
        if prev_names and is_propn[i]:
            share = 0.03 / len(prev_names)
            for j in prev_names:
                row[j] += share

        # Repetition of earlier identical content tokens
        for j in range(0, i - 1):
            if keys[j] == keys[i] and not is_boundary[j]:
                row[j] += 0.04 if is_propn[i] else 0.03

    M = apply_causal_mask(M)
    return tokens, make_row_stochastic(M)
