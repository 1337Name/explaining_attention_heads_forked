def predict_attention_map(sentence: str, tokenizer):
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    doc = spacy_parse(sentence)
    align = align_tokens_to_spacy(sentence, tokens, tokenizer)

    raw = [t.lstrip("\u2581") for t in tokens]
    surf = [r.lower() for r in raw]

    # Linguistic features from spaCy alignment
    is_rel = np.zeros(n, dtype=bool)
    is_punct = np.zeros(n, dtype=bool)
    is_noun = np.zeros(n, dtype=bool)
    for i in range(n):
        for k in align[i]:
            w = doc[k]
            if w.pos_ in ("AUX", "ADP", "VERB") or w.lemma_ == "be":
                is_rel[i] = True
            if w.pos_ in ("NOUN", "PROPN"):
                is_noun[i] = True
            if w.is_punct:
                is_punct[i] = True

    # Shape-based label detection: short capitalized alphanumeric token
    is_label = np.array([
        (0 < len(r) <= 2) and r.isalnum() and r[:1].isupper() for r in raw
    ])

    # Slot markers: a repeated token immediately followed by a label
    is_marker = np.zeros(n, dtype=bool)
    for j in range(n - 1):
        if is_label[j + 1] and surf.count(surf[j]) >= 2 and not is_punct[j]:
            is_marker[j] = True

    after_marker = np.zeros(n, dtype=bool)
    for i in range(1, n):
        after_marker[i] = is_label[i] and is_marker[i - 1]

    # Query: the most recent label that has an earlier occurrence.
    q = None
    for k in range(n - 1, -1, -1):
        if is_label[k] and surf.count(surf[k]) >= 2:
            q = k
            break

    # Earlier occurrences of the query label, and the content nouns that
    # precede their markers (markers/labels are excluded: a slot marker is
    # itself often tagged NOUN and must not be mistaken for content).
    label_targets, noun_targets = [], []
    if q is not None:
        label_targets = [j for j in range(q) if is_label[j] and surf[j] == surf[q]]
        for j in label_targets:
            for p in range(j - 1, max(-1, j - 8), -1):
                if is_noun[p] and not is_marker[p] and not is_label[p]:
                    noun_targets.append(p)
                    break

    # The query's own marker: the token directly before the query label.
    query_marker = q - 1 if (q is not None and q >= 1 and is_marker[q - 1]) else None

    M = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        prev_markers = [j for j in range(i) if is_marker[j]]
        k_m = len(prev_markers)
        rel_row = is_rel[i] and not is_marker[i] and not after_marker[i]

        # Sink mass decays as more slot markers accumulate; the rest is
        # spread roughly uniformly over earlier markers.
        if is_marker[i] or after_marker[i]:
            sink, marker_mass = 0.85, 0.0
        elif rel_row:
            if k_m:
                sink = max(0.20, 0.42 - 0.03 * k_m)
                marker_mass = 1.0 - sink - 0.06
            else:
                sink, marker_mass = 0.85, 0.0
        elif is_punct[i]:
            sink = 0.55 if k_m else 0.80
            marker_mass = 0.30 if k_m else 0.0
        else:
            sink = 0.80 if k_m else 0.85
            marker_mass = 0.10 if k_m else 0.0

        M[i, 0] += sink
        M[i, i] += 0.03
        if i > 0:
            M[i, i - 1] += 0.03
        if after_marker[i] and i > 0:
            M[i, i - 1] += 0.05

        # Uniform spread over earlier slot markers
        if k_m and marker_mass > 0:
            for j in prev_markers:
                M[i, j] += marker_mass / k_m

        # Query-side retrieval
        if q is not None and i >= q:
            # Rows right after the query label look back at the query's own
            # marker (the box being asked about).
            if query_marker is not None and i <= q + 1:
                M[i, query_marker] += 0.20
            # Final answer-position rows: weak retrieval of content nouns
            # tied to earlier occurrences of the query label; the query
            # marker stays the dominant target.
            if i >= n - 2:
                if query_marker is not None and i <= q + 2:
                    M[i, query_marker] += 0.10
                for p in noun_targets:
                    M[i, p] += 0.10 / len(noun_targets)
                for j in label_targets:
                    M[i, j] += 0.05 / len(label_targets)

    M = apply_causal_mask(M)
    M = make_row_stochastic(M)
    return tokens, M
