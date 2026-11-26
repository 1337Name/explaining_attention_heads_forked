def predict_attention_map(sentence: str, tokenizer):
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    if n == 0:
        return tokens, np.zeros((0, 0), dtype=np.float64)
    doc = spacy_parse(sentence)
    al = align_tokens_to_spacy(sentence, tokens, tokenizer)
    sp2tok = align_spacy_to_tokens(sentence, tokens, tokenizer)

    surface = [t.strip("\u2581").lower() for t in tokens]
    pos = [doc[al[i][0]].pos_ if al[i] else "X" for i in range(n)]
    is_content = [p in ("NOUN", "PROPN") for p in pos]
    is_punct = [p == "PUNCT" or surface[i] == "" for i, p in enumerate(pos)]
    is_det = [p == "DET" for p in pos]
    # Tokens that keep less mass on the sink: punctuation and determiners
    is_low_sink = [is_punct[i] or is_det[i] for i in range(n)]

    def subject_of(j):
        """Model index of the grammatical subject of the clause containing token j."""
        if not al[j]:
            return None
        cur = doc[al[j][0]]
        subj = None
        for _ in range(30):
            if cur.dep_ in ("nsubj", "nsubjpass"):
                subj = cur
                break
            h = cur.head
            if h.i == cur.i:
                break
            subs = [c for c in h.children if c.dep_ in ("nsubj", "nsubjpass")]
            if subs:
                subj = subs[0]
                break
            cur = h
        if subj is None:
            return None
        cand = sp2tok[subj.i]
        return cand[-1] if cand else None

    W = np.zeros((n, n), dtype=np.float64)
    W[0, 0] = 1.0  # first token can only attend to itself

    for i in range(1, n):
        # Sink strength: most rows are sink-dominated; determiners/punctuation
        # spread more mass to the preceding content of the clause.
        s = 0.6 if is_low_sink[i] else 0.9
        W[i, 0] = s

        scores = np.zeros(i + 1, dtype=np.float64)
        for j in range(1, i):
            sc = 0.0
            if j == i - 1:                       # weak local recency
                sc += 0.3
            if is_content[j]:                    # recent content words
                sc += 1.0 / (1.0 + 0.05 * (i - j))
            if is_punct[j]:                      # clause delimiters
                sc += 0.3
            if surface[j] == surface[i] and not is_punct[i]:
                sc += 0.5 * max(0.0, embedding_similarity(tokens, i, j, tokenizer))
            scores[j] = sc
        # Self-attention, stronger for low-sink tokens
        scores[i] = 0.5 if is_low_sink[i] else 0.1

        if i >= 2 and not is_punct[i - 1]:
            # Induction-style: the previous token occurred earlier; attend to the
            # subject of the clause that contained that earlier occurrence.
            for j in range(i - 2, 0, -1):
                if surface[j] == surface[i - 1]:
                    t = subject_of(j)
                    if t is not None and 0 < t <= i:
                        scores[t] += 1.0
                    break

        if not is_punct[i]:
            # Weaker version for a repeated current token.
            for j in range(i - 1, 0, -1):
                if surface[j] == surface[i]:
                    t = subject_of(j)
                    if t is not None and 0 < t <= i:
                        scores[t] += 0.3
                    break

        total = scores[1:i + 1].sum()
        if total > 0:
            W[i, 1:i + 1] = (1.0 - s) * scores[1:i + 1] / total
        else:
            W[i, 0] = 1.0  # nothing else to attend to

    W = apply_causal_mask(W)
    W = make_row_stochastic(W)
    return tokens, W
