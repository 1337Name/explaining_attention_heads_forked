def predict_attention_map(sentence: str, tokenizer):
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    if n == 0:
        return tokens, np.zeros((0, 0))

    doc = spacy_parse(sentence)
    align = align_tokens_to_spacy(sentence, tokens, tokenizer)

    # Flag person-name tokens and conjunction tokens
    name = np.zeros(n, dtype=bool)
    conj = np.zeros(n, dtype=bool)
    for ti, sids in enumerate(align):
        for si in sids:
            if si >= len(doc):
                continue
            w = doc[si]
            if w.ent_type_ == "PERSON" or w.pos_ == "PROPN":
                name[ti] = True
            if w.lower_ in ("and", "or"):
                conj[ti] = True

    # Repeated-mention detection
    cores = [t.lstrip("\u0120").lower() for t in tokens]
    repeat = np.zeros(n, dtype=bool)
    for i in range(n):
        if name[i]:
            repeat[i] = any(name[j] and cores[j] == cores[i] for j in range(i))

    # Index of the first name in the sentence (head of the first pair)
    name_idx = np.where(name)[0]
    first_name = int(name_idx[0]) if len(name_idx) > 0 else -1

    # Fronted subordinate clause ("When X and Y ..., X ...") detection
    fronted_sub = len(doc) > 0 and doc[0].dep_ == "mark"

    logits = np.full((n, n), -1e9, dtype=np.float64)
    for i in range(n):
        z = np.zeros(i + 1, dtype=np.float64)
        if name[i] and repeat[i]:
            # Earliest earlier mention of the same name
            fm = next(j for j in range(i) if name[j] and cores[j] == cores[i])
            other = np.array([name[j] and cores[j] != cores[i] for j in range(i + 1)])
            if fm != first_name:
                # NEW: re-mention of the second name of an earlier pair
                # (e.g. "Kelly and Sara ... Sara"): near-pure sink attention,
                # no pull toward the conjunction or other names.
                z[0] = 4.5
                z[i] = -3.0
            elif i > 0 and tokens[i - 1].lstrip("\u0120") == ",":
                if fronted_sub and conj[: i + 1].any():
                    # NEW: clause-initial subject re-mention in a sentence that
                    # opens with a fronted subordinate clause. Real attention
                    # is split across sink, conjunction, and the other name
                    # rather than dominated by the sink.
                    z[0] = 4.0
                    z[other] = 3.5
                    z[conj[: i + 1]] = 4.5
                    z[i] = -3.0
                else:
                    # Clause-initial re-mention after a comma (e.g. "..., Erica gave"):
                    # stronger sink, weaker conjunction and other-name attention.
                    z[0] = 5.0
                    z[other] = 2.5
                    z[conj[: i + 1]] = 3.5
                    z[i] = -3.0
            else:
                # Repeated-mention name: sink + conjunction + other (first-mention) names,
                # while suppressing self / same-name attention
                z[0] = 5.0
                z[other] = 4.0
                z[conj[: i + 1]] = 4.75
                z[i] = -3.0
        elif name[i]:
            # First-mention name: essentially pure attention-sink
            z[0] = 8.0
        else:
            # Strong attention-sink bias on the first token
            z[0] = 8.0
        z[0] = max(z[0], z[0])  # keep sink logit explicit
        logits[i, : i + 1] = z

    # Row-wise softmax over the causal support
    m = np.full((n, n), 0.0, dtype=np.float64)
    for i in range(n):
        row = logits[i, : i + 1]
        row = row - row.max()
        e = np.exp(row)
        m[i, : i + 1] = e / e.sum()

    m = apply_causal_mask(m)
    m = make_row_stochastic(m)
    return tokens, m
