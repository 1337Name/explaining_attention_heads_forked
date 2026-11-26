def predict_attention_map(sentence: str, tokenizer):
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    m = np.zeros((n, n), dtype=np.float64)
    m[0, 0] = 1.0

    doc = spacy_parse(sentence)
    aligned = align_tokens_to_spacy(sentence, tokens, tokenizer)

    def is_punct(t):
        s = t.replace("\u2581", "").strip()
        return len(s) > 0 and all(not c.isalnum() for c in s)

    punct = [is_punct(t) for t in tokens]

    # content-word test from spaCy POS (proper nouns, nouns, numbers, symbols-as-words)
    content = [False] * n
    for idx in range(n):
        if punct[idx] or idx == 0:
            continue
        for k in aligned[idx]:
            if k < len(doc) and doc[k].pos_ in ("PROPN", "NOUN", "NUM", "X"):
                content[idx] = True
                break

    for i in range(1, n):
        row = np.zeros(i + 1, dtype=np.float64)
        # earlier occurrences of the same token (position 0 is the sink, skip it)
        matches = [j for j in range(1, i) if tokens[j] == tokens[i]]
        k = len(matches)

        if k == 0:
            # novel token: sink takes nearly all mass, small share to previous token,
            # tiny diffuse remainder over earlier content positions
            row[0] += 0.96
            row[i - 1] += 0.02
            if i > 1:
                row[1:i] += 0.02 / (i - 1)
            else:
                row[0] += 0.02
        else:
            # does an earlier occurrence share the same (content) previous token?
            # then the head copies from that occurrence instead of the sink
            ctx = np.array(
                [1.0 if (content[i - 1] and tokens[j - 1] == tokens[i - 1]) else 0.0
                 for j in matches],
                dtype=np.float64,
            )

            if punct[i]:
                sink = 0.90
            else:
                sink = 0.45 + 0.40 * np.exp(-1.0 * (k - 1))
                if content[i]:
                    if ctx.any():
                        sink = 0.10          # repeated (content) bigram -> copy
                    elif k >= 2:
                        sink = min(sink, 0.40)  # repeated content word: share with earlier ones

            rest = max(0.0, 1.0 - sink - 0.02)

            # mild recency preference, strong preference for context-matched occurrences
            w = np.exp(0.3 * np.arange(k, dtype=np.float64)) * (1.0 + 2.0 * ctx)
            w /= w.sum()
            for wi, j in zip(w, matches):
                row[j] += rest * wi

            row[0] += sink
            row[i - 1] += 0.02

        m[i, : i + 1] = row

    m = apply_causal_mask(m)
    return tokens, make_row_stochastic(m)
