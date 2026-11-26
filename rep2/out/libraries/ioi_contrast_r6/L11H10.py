def predict_attention_map(sentence: str, tokenizer):
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    clean = [t.lstrip("\u0120") for t in tokens]
    key = [c.lower() for c in clean]

    # spaCy part-of-speech and dependency label per model token (fallback "X" / "").
    tpos = ["X"] * n
    dep = [""] * n
    try:
        doc = spacy_parse(sentence)
        align = align_tokens_to_spacy(sentence, tokens, tokenizer)
        for ti, sids in enumerate(align[:n]):
            if sids and sids[0] < len(doc):
                w = doc[sids[0]]
                tpos[ti] = w.pos_
                dep[ti] = w.dep_
    except Exception:
        pass

    # Token shape features.
    is_name = [i > 0 and c[:1].isupper() and c.isalpha() for i, c in enumerate(clean)]
    is_punct = [len(c) > 0 and not any(ch.isalnum() for ch in c) for c in clean]

    # Repetition of names within the sentence.
    name_count = {}
    for j in range(n):
        if is_name[j]:
            name_count[key[j]] = name_count.get(key[j], 0) + 1
    dup = [is_name[j] and name_count[key[j]] > 1 for j in range(n)]

    # Clause boundary: last punctuation token that is not the final token.
    punct_pos = [i for i in range(1, n - 1) if is_punct[i]]
    boundary = punct_pos[-1] if punct_pos else -1
    seg2_start = boundary + 1

    M = np.zeros((n, n), dtype=np.float64)
    M[0, 0] = 1.0

    for i in range(1, n):
        in_seg2 = i >= seg2_start
        is_last = (i == n - 1)
        p = tpos[i]

        # Role-dependent budget: (first-token sink, previous-token, earlier-name lookup).
        if is_punct[i]:
            sink, prev_mass, name_mass = 0.20, 0.03, 0.70
        elif is_name[i]:
            sink, prev_mass, name_mass = 0.65, 0.12, 0.18
        elif is_last:
            # Final position in the clause: almost all mass goes to earlier names.
            sink, prev_mass, name_mass = 0.10, 0.03, 0.85
        elif in_seg2 and p == "VERB":
            sink, prev_mass, name_mass = 0.12, 0.03, 0.75
        elif in_seg2:
            sink, prev_mass, name_mass = 0.70, 0.03, 0.20
        else:
            sink, prev_mass, name_mass = 0.80, 0.03, 0.10

        # Coordination link: a conjunction, a conjoined element, or a token right after a
        # conjunction reads the immediately preceding token (the other element of the pair).
        coord_link = (not is_punct[i]) and (dep[i] in ("cc", "conj") or dep[i - 1] == "cc") \
            and not is_last
        if coord_link:
            if is_name[i]:
                sink, prev_mass, name_mass = 0.55, 0.26, 0.15
            else:
                sink, prev_mass, name_mass = 0.62, 0.25, 0.06

        self_mass = max(0.0, 1.0 - sink - prev_mass - name_mass)

        M[i, 0] += sink
        M[i, i - 1] += prev_mass

        # Earlier names as lookup candidates.
        cands = [j for j in range(1, i) if is_name[j]]
        if cands:
            weights = []
            for j in cands:
                w = 1.0
                if key[j] == key[i]:
                    w *= 0.3                       # same name repeated: weak lookup
                if is_punct[i]:
                    w *= 1.0 + j / i               # punctuation favors the most recent name
                elif in_seg2 and not is_name[i]:
                    # later content favors the non-repeated name (about 3:1 over repeated ones)
                    w *= 0.35 if dup[j] else 1.0
                weights.append(w)
            total = sum(weights)
            for j, w in zip(cands, weights):
                M[i, j] += name_mass * w / total
        else:
            M[i, 0] += name_mass

        M[i, i] += self_mass

        # Small repetition bonus: identical earlier non-name, non-punct token.
        if not is_name[i] and not is_punct[i]:
            rep = [j for j in range(i) if key[j] == key[i] and j > 0]
            if rep:
                last = rep[-1]
                M[i, last] += 0.04
                M[i, i] = max(0.0, M[i, i] - 0.04)

    M = apply_causal_mask(M)
    return tokens, make_row_stochastic(M)
