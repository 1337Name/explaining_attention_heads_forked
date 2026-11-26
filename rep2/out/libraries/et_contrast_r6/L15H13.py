def predict_attention_map(sentence: str, tokenizer):
    from collections import Counter

    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    clean = [t.replace("\u2581", "").strip() for t in tokens]
    key = [c.lower() for c in clean]
    stop = _get_nlp().Defaults.stop_words
    A = np.zeros((n, n), dtype=np.float64)

    # Part-of-speech per model token (from spaCy alignment)
    doc = spacy_parse(sentence)
    al = align_tokens_to_spacy(sentence, tokens, tokenizer)
    pos = [doc[s[0]].pos_ if s else "X" for s in al]

    # Recurrence: how many times each surface form occurs, and running occurrence index.
    counts = Counter(k for k in key if k)
    running = Counter()
    occ = [0] * n
    for j, k in enumerate(key):
        if k:
            running[k] += 1
            occ[j] = running[k]
    rep = [bool(key[j]) and counts[key[j]] >= 2 for j in range(n)]

    # Recurring content-like tokens that are at least their second occurrence:
    # these are the recurring "slot" labels the head looks back to.
    recur = [rep[j] and occ[j] >= 2 and pos[j] in ("PROPN", "NOUN") for j in range(n)]
    # Repeated function-like tokens (adposition / auxiliary) that follow the template.
    func_rep = [rep[j] and pos[j] in ("ADP", "AUX") for j in range(n)]

    def is_code(s):
        # short all-caps alphabetic token, e.g. a label/code letter
        return 0 < len(s) <= 2 and s.isalpha() and s.isupper()

    # Query: last code token that is preceded by some marker word.
    qs = [k for k in range(1, n) if is_code(clean[k]) and clean[k - 1] != ""]
    target, cands, verb = None, [], None
    if qs:
        q = qs[-1]
        marker = clean[q - 1]
        letter = clean[q]
        for k in qs[:-1]:
            if clean[k - 1] != marker:
                continue
            noun = None
            m = k - 2
            while m >= 0:
                s = clean[m]
                if s and s.isalpha() and s.lower() not in stop \
                        and s != marker and not is_code(s):
                    noun = m
                    break
                m -= 1
            if noun is None:
                continue
            cands.append(noun)
            if clean[k] == letter:
                target = noun
        verb = q + 1 if q + 1 < n else None

    def add(row, j, w, i):
        if 0 <= j <= i:
            row[j] = row.get(j, 0.0) + w

    for i in range(n):
        row = {}
        if target is not None and verb is not None and i == verb:
            # retrieval query: the token after the final code letter.
            add(row, 0, 0.20, i)
            add(row, target, 0.60, i)
            others = [c for c in cands if c != target and c <= i]
            for c in others:
                add(row, c, 0.10 / max(1, len(cands) - 1), i)
        elif target is not None and verb is not None and i == verb + 1:
            add(row, 0, 0.10, i)
            add(row, target, 0.60, i)
            others = [c for c in cands if c != target and c <= i]
            for c in others:
                add(row, c, 0.15 / max(1, len(cands) - 1), i)
        else:
            prev_recur = [j for j in range(i) if recur[j]]
            if func_rep[i] and prev_recur:
                # Repeated function token inside a recurring template: look back
                # to the most recent recurring slot labels, weighted by recency.
                sink_w, slot_mass = 0.40, 0.50
                ranked = sorted(prev_recur, reverse=True)  # most recent first
                raw = np.array([0.6 ** r for r in range(len(ranked))])
                raw = raw / raw.sum()
                for j, w in zip(ranked, raw):
                    add(row, j, slot_mass * w, i)
            else:
                sink_w = 0.88
            add(row, 0, sink_w, i)
            add(row, i - 1, 0.03 if i > 0 else 0.0, i)

        for j, w in row.items():
            A[i, j] += w

    A = apply_causal_mask(A)
    A = make_row_stochastic(A)
    return tokens, A
