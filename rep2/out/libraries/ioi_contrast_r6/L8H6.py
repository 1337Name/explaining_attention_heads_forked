def predict_attention_map(sentence: str, tokenizer):
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    words = [t.lstrip("\u0120").strip() for t in tokens]
    doc = spacy_parse(sentence)
    align = align_tokens_to_spacy(sentence, tokens, tokenizer)

    def sp(i):
        return [doc[k] for k in align[i] if k < len(doc)]

    def pos_set(i):
        return {w.pos_ for w in sp(i)}

    def is_name_like(i):
        # Capitalized word-initial token (not the first token)
        return i > 0 and tokens[i].startswith("\u0120") and words[i][:1].isupper()

    def is_conj(i):
        return "CCONJ" in pos_set(i)

    def is_dative(i):
        return any(w.dep_ == "dative" for w in sp(i))

    def takes_dative(i):
        return any(c.dep_ == "dative" for w in sp(i) for c in w.children)

    def is_punct(i):
        return any(w.pos_ == "PUNCT" for w in sp(i))

    # Latest name-like token that repeats an earlier word (the repeated subject)
    s2 = None
    for i in range(n - 1, 0, -1):
        if is_name_like(i) and any(words[j] == words[i] for j in range(i)):
            s2 = i
            break

    M = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        row = M[i]
        if s2 is not None and i == s2:
            # Repeated subject: mostly sink, some on the preceding token,
            # some on its earlier occurrence, diffuse share over the clause
            row[0] += 0.6
            if i > 0:
                row[i - 1] += 0.15
            first = [j for j in range(i) if words[j] == words[i]]
            for j in first:
                row[j] += 0.05 / len(first)
            span = list(range(1, max(i - 1, 1)))
            for j in span:
                row[j] += 0.2 / len(span)
        elif s2 is not None and i > s2 and is_dative(i):
            # Dative object after the repeated subject: read the subject back
            row[s2] += 0.82
            row[0] += 0.12
            row[i] += 0.03
        elif s2 is not None and i > s2 and i == n - 1:
            # Final position (about to predict the next word) reads the repeated subject
            row[s2] += 0.8
            row[0] += 0.12
            row[i] += 0.08
        elif s2 is not None and i > s2 and takes_dative(i):
            # Ditransitive verb after the repeated subject (any distance): read subject back
            row[s2] += 0.5
            row[0] += 0.4
            row[i] += 0.05
        elif s2 is not None and i == s2 + 1:
            # Token right after the repeated subject: mostly sink
            row[s2] += 0.1
            row[0] += 0.85
            row[i] += 0.05
        elif i > 0 and is_conj(i) and is_name_like(i - 1):
            # Conjunction right after a name: look at that name
            row[i - 1] += 0.8
            row[0] += 0.15
        elif i > 0 and is_conj(i - 1):
            # Token right after a conjunction: weak attention to the conjunction
            row[i - 1] += 0.2
            row[0] += 0.75
            row[i] += 0.05
        elif i > 0 and is_punct(i) and any(is_name_like(j) for j in range(1, i)):
            # Punctuation: spread attention over earlier names and the clause, rest to sink
            names = [j for j in range(1, i) if is_name_like(j)]
            for j in names:
                row[j] += 0.3 / len(names)
            clause = [j for j in range(1, i) if not is_punct(j)]
            for j in clause:
                row[j] += 0.15 / len(clause)
            row[0] += 0.4
            row[i] += 0.1
        else:
            # Default: sink on the first token, small share on self and on earlier names
            names = [j for j in range(1, i) if is_name_like(j)]
            row[0] += 0.85
            row[i] += 0.05
            if names:
                for j in names:
                    row[j] += 0.10 / len(names)
            else:
                row[0] += 0.10

    M = apply_causal_mask(M)
    M = make_row_stochastic(M)
    return tokens, M
