def predict_attention_map(sentence: str, tokenizer):
    import string

    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    M = np.zeros((n, n), dtype=np.float64)
    if n == 0:
        return tokens, M

    # Positional/token-level features via spaCy-to-token alignment.
    doc = _get_nlp()(sentence)
    sp2m = align_spacy_to_tokens(sentence, tokens, tokenizer)
    pos_of = [""] * n
    for w in doc:
        for t in sp2m[w.i]:
            if 0 <= t < n:
                pos_of[t] = w.pos_

    def is_punct(tok):
        s = tok.replace("\u2581", "")
        return len(s) > 0 and all(c in string.punctuation for c in s)

    content = [pos_of[k] in ("NOUN", "PROPN") for k in range(n)]

    # 1) Repeated-bigram query start.
    seen = {}
    last_rep = None
    last_matches = []
    for i in range(1, n):
        key = (tokens[i - 1], tokens[i])
        if key in seen:
            last_rep = i
            last_matches = list(seen[key])
        seen.setdefault(key, []).append(i)
    Q = last_rep if last_rep is not None else n

    # 2) Clause subjects before the query region (generalized pool).
    subj_tokens = []
    if last_rep is not None:
        for w in doc:
            if w.dep_ in ("nsubj", "nsubjpass") and w.pos_ in ("NOUN", "PROPN"):
                for t in sp2m[w.i]:
                    if 1 <= t < Q and t not in subj_tokens:
                        subj_tokens.append(t)
    subj_tokens.sort()

    # 3) Attention rows.
    for i in range(n):
        if i == 0:
            M[0, 0] = 1.0
            continue

        # Sink depends on the query token's role: content/determiner/punct
        # tokens dump more mass on the first token; verbs/adpositions/aux
        # send relatively more mass to earlier context. In the query region
        # the sink is weaker and mass is spread over earlier subjects.
        if i < Q:
            if pos_of[i] in ("AUX", "ADP", "VERB", "PART", "SCONJ", "CCONJ"):
                sink = 0.80
            elif pos_of[i] in ("PUNCT", "DET", "PROPN", "NOUN"):
                sink = 0.92
            else:
                sink = 0.86
        else:
            sink = 0.62
        M[i, 0] += sink

        # Weak previous-token and self attention.
        M[i, i - 1] += 0.03
        M[i, i] += 0.02

        # Repetition: identical earlier tokens matter mostly for content words.
        reps = [j for j in range(1, i - 1) if tokens[j] == tokens[i]]
        if reps:
            w_rep = 0.07 if content[i] else 0.02
            for j in reps:
                M[i, j] += w_rep / len(reps)

        # Induction-like: tokens that followed an earlier occurrence of the current token.
        ind = [j for j in range(2, i) if tokens[j - 1] == tokens[i] and tokens[j] != tokens[i]]
        for j in ind:
            M[i, j] += 0.03 / len(ind)

        # Clause-boundary: non-content body tokens look back to the most
        # recent punctuation mark (start of the current clause).
        if i < Q and not content[i] and pos_of[i] in ("AUX", "ADP", "VERB", "PART"):
            bounds = [j for j in range(1, i) if is_punct(tokens[j])]
            if bounds:
                M[i, bounds[-1]] += 0.04

        # Query region: diffuse attention over earlier clause subjects,
        # evenly weighted (no special first-subject bonus).
        if i >= Q:
            pool = [t for t in subj_tokens if t < i]
            if pool:
                for t in pool:
                    M[i, t] += 0.16 / len(pool)

    M = apply_causal_mask(M)
    return tokens, make_row_stochastic(M)
