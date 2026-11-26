def predict_attention_map(sentence: str, tokenizer):
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    M = np.zeros((n, n), dtype=np.float64)
    if n == 0:
        return tokens, M
    if n == 1:
        M[0, 0] = 1.0
        return tokens, M

    SP = "\u2581"
    doc = spacy_parse(sentence)
    fwd = align_tokens_to_spacy(sentence, tokens, tokenizer)   # model idx -> spaCy idxs
    inv = align_spacy_to_tokens(sentence, tokens, tokenizer)   # spaCy idx -> model idxs
    sents = list(doc.sents)
    last_start = sents[-1].start if sents else 0

    # Per model-token linguistic features (from the aligned spaCy token).
    pos, dep, words = [], [], []
    for i in range(n):
        ids = [k for k in fwd[i] if k < len(doc)] if i < len(fwd) else []
        if ids:
            w = doc[ids[0]]
            pos.append(w.pos_)
            dep.append(w.dep_)
        else:
            pos.append("X")
            dep.append("")
        words.append(tokens[i].replace(SP, "").lower())

    def is_content(w):
        return (not w.is_stop) and w.pos_ in ("PROPN", "NOUN", "NUM", "X")

    def subject_of(u):
        node = u
        for _ in range(8):
            if node.pos_ in ("VERB", "AUX"):
                break
            if node.head is node:
                return None
            node = node.head
        else:
            return None
        for c in node.children:
            if c.dep_ in ("nsubj", "nsubjpass") and c.i < last_start:
                return c
        return None

    # Lookup target: rightmost content token in the final sentence that repeats
    # an earlier content token whose earlier occurrence has a subject.
    targets = []
    for w in reversed(list(doc[last_start:])):
        if not is_content(w):
            continue
        found = []
        for u in doc[:last_start]:
            if not is_content(u) or u.text.lower() != w.text.lower():
                continue
            s = subject_of(u)
            if s is not None and s.i != u.i and s.i < len(inv) and inv[s.i]:
                found.append(inv[s.i][0])
        if found:
            targets = sorted(set(j for j in found if 0 <= j < n))
            break

    # Which earlier positions are "entity-like" (nouns / subjects), used as
    # the destination of diffuse mass from function-word and punctuation rows.
    entity_like = [pos[j] in ("NOUN", "PROPN") for j in range(n)]
    subj_like = [dep[j] in ("nsubj", "nsubjpass") for j in range(n)]

    for i in range(n):
        row = np.zeros(n, dtype=np.float64)
        if i == 0:
            row[0] = 1.0
            M[i] = row
            continue

        # Strength of the sink depends on token type: function words and
        # punctuation spread more mass onto earlier content.
        if pos[i] == "DET":
            sink = 0.6
        elif pos[i] == "PUNCT":
            sink = 0.8
        else:
            sink = 0.93

        row[0] += sink
        row[i - 1] += 0.02
        row[i] += 0.01
        resid = max(0.0, 1.0 - sink - 0.03)

        if pos[i] in ("DET", "PUNCT"):
            cand = [j for j in range(1, i + 1) if entity_like[j]]
            if not cand:
                cand = list(range(1, i + 1))
            weights = np.array([2.0 if subj_like[j] else 1.0 for j in cand])
            weights /= weights.sum()
            for j, wgt in zip(cand, weights):
                row[j] += resid * wgt
        else:
            cand = list(range(1, i + 1))
            for j in cand:
                row[j] += resid / len(cand)

        M[i] = row

    # Final (answer) position: part of the mass is moved from the sink toward
    # the subject(s) of the earlier clause(s) sharing the query label.
    if targets:
        i = n - 1
        t_dist = np.zeros(n, dtype=np.float64)
        for j in targets:
            if j <= i:
                t_dist[j] += 1.0 / len(targets)
        if t_dist.sum() > 0:
            M[i] = 0.7 * M[i] + 0.3 * t_dist

    M = apply_causal_mask(M)
    M = make_row_stochastic(M)
    return tokens, M
