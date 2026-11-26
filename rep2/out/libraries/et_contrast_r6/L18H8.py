def predict_attention_map(sentence: str, tokenizer):
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    M = np.zeros((n, n), dtype=np.float64)
    if n == 0:
        return tokens, M

    doc = spacy_parse(sentence)
    al = align_tokens_to_spacy(sentence, tokens, tokenizer)

    # Normalized surface forms (SentencePiece marker removed, lowercased)
    clean = [t.replace("\u2581", "").strip().lower() for t in tokens]
    is_word = [any(ch.isalnum() for ch in c) for c in clean]
    is_noun = []
    for i in range(n):
        ok = False
        for k in al[i]:
            if k < len(doc) and doc[k].pos_ in ("NOUN", "PROPN"):
                ok = True
        is_noun.append(ok and is_word[i])

    # Box-letter link for each token: the token right after the next
    # occurrence of a repeated "label" token, used to match a noun to its
    # location letter.
    def linked_letter(j):
        # look a few tokens ahead for the next "box" and the token after it
        for k in range(j + 1, min(n - 1, j + 10)):
            if clean[k] == "box":
                return clean[k + 1]
        return None

    box_idx = [i for i in range(n) if clean[i] == "box"]

    for i in range(n):
        if i == 0:
            M[0, 0] = 1.0
            continue

        row = np.zeros(n)
        sink = 0.9

        if i == n - 1:
            # Prediction position: look up the nouns whose linked location
            # matches the query location (most recent "box" before this point).
            prev_box = [b for b in box_idx if b < i - 1]
            query_letter = clean[prev_box[-1] + 1] if prev_box else None
            scores = {}
            for j in range(1, i):
                if not is_noun[j]:
                    continue
                s = np.exp(-(i - j) / 25.0)
                if query_letter is not None and linked_letter(j) == query_letter:
                    s += 1.0
                scores[j] = s
            if scores:
                total = sum(scores.values())
                sink = 0.3
                for j, s in scores.items():
                    row[j] += 0.6 * s / total
            row[0] += sink

        elif clean[i] == "in":
            # Prepositions attend to earlier "box" tokens, recent ones more.
            prev = [b for b in box_idx if b < i]
            if prev:
                w = np.array([np.exp(-(i - b) / 20.0) for b in prev])
                w = w / w.sum()
                sink = 0.4
                for b, wi in zip(prev, w):
                    row[b] += 0.5 * wi
            row[0] += sink

        else:
            # Default: mostly sink, with a little weight on earlier repeats
            # of the same word.
            reps = [j for j in range(1, i) if clean[j] == clean[i] and is_word[i]]
            if reps:
                for j in reps:
                    row[j] += 0.05 / len(reps)
            row[0] += sink

        M[i] = row

    M = apply_causal_mask(M)
    M = make_row_stochastic(M)
    return tokens, M
