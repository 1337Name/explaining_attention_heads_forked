def predict_attention_map(sentence: str, tokenizer):
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    M = np.zeros((n, n), dtype=np.float64)

    # Linguistic features from spaCy, aligned to model tokens
    doc = spacy_parse(sentence)
    align = align_tokens_to_spacy(sentence, tokens, tokenizer)
    pos = []
    for sids in align:
        pos.append(doc[sids[0]].pos_ if sids and sids[0] < len(doc) else "X")

    def is_transfer(k):
        # verb that takes a direct/dative object (its object is still to come
        # or is being produced), as opposed to verbs with only clausal complements
        if not align[k]:
            return False
        sid = align[k][0]
        if sid >= len(doc):
            return False
        w = doc[sid]
        return w.pos_ == "VERB" and any(c.dep_ in ("dobj", "dative") for c in w.children)

    def strip(t):
        return t.lstrip("\u0120").lower()

    def is_name(k):
        # capitalized word with leading-space marker, not the sentence-initial token
        t = tokens[k]
        s = t.lstrip("\u0120")
        return k > 0 and t.startswith("\u0120") and s[:1].isupper()

    def is_boundary(k):
        # punctuation-only token (clause/sentence boundary)
        s = tokens[k].lstrip("\u0120")
        return len(s) > 0 and not any(ch.isalnum() for ch in s)

    # Repeated-name mechanism: the subject is the first name that repeats an earlier name
    subj = None
    for k in range(1, n):
        if not is_name(k):
            continue
        if any(is_name(j) and strip(tokens[j]) == strip(tokens[k]) for j in range(1, k)):
            subj = k
            break

    subj_key = strip(tokens[subj]) if subj is not None else None
    subj_first = None
    if subj is not None:
        subj_first = min(j for j in range(1, n)
                         if is_name(j) and strip(tokens[j]) == subj_key)

    # Indirect-object candidates: earlier names that differ from the subject
    cands = []
    if subj is not None:
        cands = [k for k in range(1, subj)
                 if is_name(k) and strip(tokens[k]) != subj_key]

    def weighted_names(base_targets):
        # Non-subject names (likely IO) weigh most; the subject's first mention
        # is next; the subject's repeated mentions weigh least.
        if not base_targets or subj is None:
            return {}
        w = {}
        for j in base_targets:
            if strip(tokens[j]) != subj_key:
                w[j] = 2.0
            elif j == subj_first:
                w[j] = 1.5
            else:
                w[j] = 0.3
        total = sum(w.values())
        return {j: v / total for j, v in w.items()}

    for i in range(n):
        row = np.zeros(n)
        if i == 0:
            row[0] = 1.0
            M[i] = row
            continue

        earlier_names = [j for j in range(1, i) if is_name(j)]
        after_subj = subj is not None and i > subj

        targets = {}
        if is_boundary(i) and earlier_names:
            # clause/sentence boundaries: sink plus mass over earlier names
            sink, name_mass = 0.60, 0.30
            targets = weighted_names(earlier_names)
        elif after_subj and cands:
            if i == n - 1:
                # final position (predicts the indirect object)
                sink, name_mass = 0.66, 0.20
                targets = {j: 1.0 / len(cands) for j in cands}
            elif is_transfer(i):
                # verb that takes an object: sink drops, names share mass, IO weighted most
                sink, name_mass = 0.55, 0.40
                targets = weighted_names(earlier_names)
            else:
                # ordinary predicate material: strong sink, little name mass
                sink, name_mass = 0.88, 0.05
                targets = {j: 1.0 / len(cands) for j in cands}
        else:
            # default: strong attention sink on the first token
            sink, name_mass = 0.90, 0.0

        row[0] += sink
        for j, w in targets.items():
            row[j] += name_mass * w

        # local spread fills the remaining mass
        remaining = max(1.0 - sink - name_mass, 0.0)
        row[i - 1] += 0.3 * remaining
        row[: i + 1] += 0.7 * remaining / (i + 1)

        M[i] = row

    M = apply_causal_mask(M)
    return tokens, make_row_stochastic(M)
