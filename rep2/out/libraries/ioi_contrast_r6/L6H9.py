def predict_attention_map(sentence: str, tokenizer):
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    M = np.zeros((n, n), dtype=np.float64)
    if n == 0:
        return tokens, M

    doc = spacy_parse(sentence)
    al = align_tokens_to_spacy(sentence, tokens, tokenizer)

    # Per model token: POS, proper-noun flag, coordinating-conjunction flag,
    # and whether the token's spaCy head has a coordinating conjunction child
    # (i.e. it is the first conjunct of a coordination).
    pos = [""] * n
    is_name = [False] * n
    is_cc = [False] * n
    has_cc_child = [False] * n
    for i, sids in enumerate(al):
        for si in sids:
            w = doc[si]
            if not pos[i]:
                pos[i] = w.pos_
            if w.pos_ == "PROPN":
                is_name[i] = True
            if w.dep_ == "cc":
                is_cc[i] = True
            if any(c.dep_ == "cc" for c in w.children):
                has_cc_child[i] = True

    key = [t.lstrip("\u0120").lower() for t in tokens]
    content_pos = {"NOUN", "PROPN", "VERB", "ADJ"}

    M[0, 0] = 1.0
    for i in range(1, n):
        prev_names = [j for j in range(1, i) if is_name[j]]
        prev_same = [j for j in range(i) if key[j] and key[j] == key[i]]

        if is_name[i] and prev_names and prev_same:
            first = prev_same[0]
            if has_cc_child[first]:
                # Repeated first conjunct of a coordination: shared mass goes
                # to the conjunction and to the competing co-referent.
                M[i, 0] = 0.50
                ccs = [j for j in range(1, i) if is_cc[j]]
                others = [j for j in range(1, i)
                          if is_name[j] and key[j] != key[i]]
                if ccs:
                    for j in ccs:
                        M[i, j] += 0.35 / len(ccs)
                else:
                    M[i, 0] += 0.35
                if others:
                    for j in others:
                        M[i, j] += 0.10 / len(others)
                else:
                    M[i, 0] += 0.10
            else:
                # Repeated later conjunct or non-coordinated name: sink-dominated.
                M[i, 0] = 0.90
                M[i, i] += 0.05
                M[i, i - 1] += 0.05

        elif is_name[i] and prev_names:
            # First mention of an entity after earlier names: almost pure sink.
            M[i, 0] = 0.97
            M[i, i] += 0.03

        elif prev_same and pos[i] in content_pos:
            j = prev_same[-1]
            target = min(j + 1, i)
            true_induction = (j - 1 >= 0 and i - 1 >= 0
                              and key[j - 1] == key[i - 1] and key[j - 1] != "")
            if true_induction:
                # Bigram repeat: induction lookup is strong, with sink fallback.
                M[i, 0] = 0.40
                M[i, target] += 0.55
                M[i, i] += 0.05
            else:
                # Single-token repeat: mostly sink, weak lookup.
                M[i, 0] = 0.82
                M[i, target] += 0.12
                M[i, i] += 0.06

        else:
            # Default: almost everything goes to the first token.
            M[i, 0] = 0.97
            M[i, i] += 0.03

    M = apply_causal_mask(M)
    M = make_row_stochastic(M)
    return tokens, M
