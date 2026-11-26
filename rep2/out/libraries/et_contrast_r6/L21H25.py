def predict_attention_map(sentence: str, tokenizer):
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    if n == 0:
        return tokens, np.zeros((0, 0))

    doc = spacy_parse(sentence)
    aligned = align_tokens_to_spacy(sentence, tokens, tokenizer)

    pos = []
    for sids in aligned:
        pos.append(doc[sids[0]].pos_ if sids else "X")

    raw = [t.lstrip("\u2581") for t in tokens]
    words = [w.lower() for w in raw]
    is_punct = [not any(ch.isalnum() for ch in raw[k]) for k in range(n)]

    # Token shape: short capitalised tokens (label-like)
    def is_label(k):
        w = raw[k]
        return 0 < len(w) <= 2 and w[:1].isupper()

    # Slot marker: token immediately followed by a label-like token
    marker = np.zeros(n)
    for j in range(n - 1):
        if is_label(j + 1) and not is_label(j):
            marker[j] = 1.0

    content = {"NOUN", "PROPN", "ADJ", "NUM"}
    fn_pos = {"AUX", "ADP", "PUNCT", "DET", "PART", "CCONJ", "SCONJ"}
    light_pos = {"AUX", "ADP", "PUNCT"}

    # Clause structure: boundaries are BOS plus punctuation tokens.
    bounds = sorted(set([0] + [k for k in range(1, n) if is_punct[k]]))

    def analog_of(i):
        prev_b = [x for x in bounds if x < i]
        if not prev_b:
            return None
        b = prev_b[-1]
        if b == 0:
            return None
        cs = b + 1
        offset = i - cs
        pb_list = [x for x in bounds if x < b]
        pb = pb_list[-1] if pb_list else 0
        ps = pb + 1 if pb > 0 else 1
        a = ps + offset
        if ps <= a < b:
            return a
        return None

    A = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        if i == 0:
            A[0, 0] = 1.0
            continue

        is_fn = pos[i] in fn_pos
        prior_same = any(words[j] == words[i] for j in range(1, i))
        prior_marker = any(marker[j] > 0 for j in range(1, i))
        a_idx = analog_of(i)

        # Sink (BOS) share
        if i == 1:
            w0 = 0.97
        elif is_label(i) or pos[i] in content:
            w0 = 0.85
        elif is_punct[i]:
            # punctuation after a clause keeps a strong sink share
            w0 = 0.7
        elif pos[i] in light_pos:
            if prior_marker:
                # function word after an earlier slot: reads slot markers broadly
                w0 = 0.25 if pos[i] == "ADP" else 0.3
            else:
                w0 = 0.5 if (prior_same or a_idx is not None) else 0.9
        elif pos[i] == "DET":
            w0 = 0.85
        elif is_fn:
            w0 = 0.8
        else:
            w0 = 0.7

        scores = np.zeros(i + 1)
        for j in range(1, i + 1):
            s = 0.0
            if j < i and words[j] == words[i]:
                s += 1.0 if not is_fn else 0.4
            elif j < i:
                s += 0.5 * max(0.0, embedding_similarity(tokens, i, j, tokenizer))

            # Positional analog in the previous clause (parallel template)
            if a_idx is not None and j == a_idx:
                s += 0.8 if is_fn else 0.3

            if is_fn:
                # Slot markers: broad preference over all earlier slots,
                # with only a mild recency bias. Punctuation reads them weakly.
                mk_gain = 0.35 if is_punct[i] else 1.0
                s += mk_gain * (1.2 * marker[j] + 1.0 * marker[j] * np.exp(-(i - j) / 25.0))
                if is_label(j):
                    s += 0.3

            if pos[j] in content:
                s += 0.4 if is_fn else 0.15

            s *= np.exp(-(i - j) / 40.0)
            scores[j] = s

        if scores[1:].sum() > 0:
            dist = scores / scores.sum()
        else:
            dist = np.zeros(i + 1)
            dist[1:] = 1.0 / i

        A[i, 0] = w0
        A[i, 1:i + 1] = (1.0 - w0) * dist[1:]
        if A[i, 1:i + 1].sum() == 0:
            A[i, 0] = 1.0

    A = apply_causal_mask(A)
    A = make_row_stochastic(A)
    return tokens, A
