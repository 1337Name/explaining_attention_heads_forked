def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    from collections import Counter

    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    if n == 0:
        return tokens, np.zeros((0, 0))

    clean = [t.lstrip("\u2581") for t in tokens]
    doc = spacy_parse(sentence)
    align = align_tokens_to_spacy(sentence, tokens, tokenizer)

    # Token-level linguistic features from spaCy
    pos = [""] * n
    is_subj = [False] * n
    for ti, sids in enumerate(align):
        for si in sids:
            w = doc[si]
            if not pos[ti]:
                pos[ti] = w.pos_
            if w.pos_ in ("NOUN", "PROPN") and w.dep_ in ("nsubj", "nsubjpass"):
                is_subj[ti] = True

    # Sentence-initial positions
    starts = {0}
    for j in range(1, n):
        if clean[j - 1] in (".", "!", "?"):
            starts.add(j)

    # Recurring non-initial capitalized token shape ("marker")
    cnt = Counter(clean[j] for j in range(n)
                  if j not in starts and clean[j][:1].isupper() and len(clean[j]) > 1)
    marker = None
    if cnt:
        best, c = cnt.most_common(1)[0]
        if c >= 2:
            marker = best
    marker_idx = [j for j in range(n) if marker is not None and clean[j] == marker]

    # Query tail: everything after the last sentence-internal period
    last_period = -1
    for i, c in enumerate(clean):
        if c == ".":
            last_period = i
    tail_start = last_period + 1 if last_period >= 0 else n

    # Query: marker in the tail followed by a token; retrieve subjects of
    # earlier clauses where the same marker+token pattern occurred.
    tail_marker = next((j for j in marker_idx if j >= tail_start), None)
    targets = []
    if tail_marker is not None and tail_marker + 1 < n:
        key = clean[tail_marker + 1]
        for j in marker_idx:
            if j < tail_start and j + 1 < n and clean[j + 1] == key:
                cands = [k for k in range(j) if is_subj[k]]
                if cands:
                    targets.append(cands[-1])
    query_start = tail_marker + 2 if tail_marker is not None else n

    def mixed_weights(idxs, favor_early=False):
        # Repeated-token attention is close to uniform over earlier candidates,
        # with only a mild positional bias (earlier for linking tokens,
        # later for other tokens).
        m = len(idxs)
        if m == 0:
            return []
        if favor_early:
            rec = np.array([0.5 ** k for k in range(m)], dtype=np.float64)
        else:
            rec = np.array([0.5 ** (m - 1 - k) for k in range(m)], dtype=np.float64)
        rec = rec / rec.sum()
        uni = np.full(m, 1.0 / m)
        return list(0.8 * uni + 0.2 * rec)

    def spread(row, idxs, total, favor_early=False):
        if not idxs or total <= 0:
            return
        w = mixed_weights(idxs, favor_early)
        for k, j in enumerate(idxs):
            row[j] += total * w[k]

    A = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        row = np.zeros(n, dtype=np.float64)
        if i == 0:
            row[0] = 1.0
            A[i] = row
            continue

        prior = [j for j in marker_idx if j < i]
        prev_is_noun = i - 1 >= 0 and pos[i - 1] in ("NOUN", "PROPN")

        if i in marker_idx:
            # Repeated marker: mostly sink, weak link to earlier markers
            row[0] = 0.8
            spread(row, prior, 0.2)
        elif pos[i] == "ADP":
            # Linking preposition: spread across earlier markers
            row[0] = 0.03
            spread(row, prior, 0.95, favor_early=True)
        elif pos[i] == "AUX":
            # Auxiliary: more marker mass when it follows a noun phrase
            if prev_is_noun:
                row[0] = 0.40
                spread(row, prior, 0.55, favor_early=True)
            else:
                row[0] = 0.45
                spread(row, prior, 0.50, favor_early=True)
        elif pos[i] == "PUNCT" or clean[i] in (".", ","):
            if clean[i] == ".":
                # Sentence-final period: diffuse over earlier markers
                row[0] = 0.4
                spread(row, prior, 0.55)
            else:
                row[0] = 0.7
                spread(row, prior, 0.25)
        else:
            # Generic token: strong BOS sink, small residual to markers
            row[0] = 0.85
            spread(row, prior, 0.12)

        # Query positions after the tail marker+token: retrieval of the
        # subject whose clause used the same marker+key pattern.
        if i >= query_start and targets:
            k = i - query_start
            tail_w = 0.3 if k == 0 else 0.1
            other_w = 0.15
            retr = 0.2 if k == 1 else 0.05
            row = np.zeros(n, dtype=np.float64)
            row[tail_marker] += tail_w
            spread(row, [j for j in prior if j != tail_marker], other_w)
            for j in targets:
                row[j] += retr / len(targets)
            row[0] += max(0.0, 1.0 - row.sum())

        row[: i + 1] = np.maximum(row[: i + 1], 0)
        A[i] = row

    A = apply_causal_mask(A)
    A = make_row_stochastic(A)
    return tokens, A
