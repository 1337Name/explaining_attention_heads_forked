def predict_attention_map(sentence: str, tokenizer):
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)

    # normalized token identity (strip SentencePiece marker, lowercase)
    norm = [t.replace("\u2581", "").strip().lower() for t in tokens]
    # token is pure punctuation (clause delimiter)
    is_punct = [bool(norm[k]) and not any(c.isalnum() for c in norm[k]) for k in range(n)]

    # spaCy part-of-speech per model token (first overlapping spaCy token)
    doc = spacy_parse(sentence)
    al = align_tokens_to_spacy(sentence, tokens, tokenizer)
    pos = [doc[sids[0]].pos_ if sids else "X" for sids in al]
    is_noun = [p in ("NOUN", "PROPN") for p in pos]
    is_func = [p in ("AUX", "VERB", "ADP") for p in pos]

    # most recent noun in the same clause (scan back until a clause delimiter)
    def clause_subject(i):
        k = i - 1
        while k >= 0 and not is_punct[k]:
            if is_noun[k]:
                return k
            k -= 1
        return None

    M = np.zeros((n, n), dtype=np.float64)
    M[0, 0] = 1.0  # first token attends to itself

    for i in range(1, n):
        copy = np.zeros(n, dtype=np.float64)

        # Rule 1: induction-style copy. If the current bigram (prev, cur) occurred
        # earlier and the earlier occurrence of `cur` is followed by a delimiter,
        # attend to that occurrence and to the delimiter after it. A clause comma
        # carries more weight than a sentence-final period.
        if norm[i]:
            for j in range(2, i):
                if (norm[j] == norm[i] and norm[j - 1] == norm[i - 1]
                        and j + 1 < i and is_punct[j + 1]):
                    delim_w = 0.50 if norm[j + 1] == "," else 0.10
                    copy[j] += 0.35
                    copy[j + 1] += delim_w

        if copy.sum() > 0:
            # copy heads take the mass; no BOS leakage
            M[i, :] += 0.85 * copy / copy.sum()
        else:
            subj = clause_subject(i) if is_func[i] else None
            if subj is not None:
                # predicate/preposition reads the clause subject, rest to sink
                M[i, 0] += 0.78
                M[i, subj] += 0.17
                M[i, i] += 0.05
            else:
                # default: strong attention sink on BOS with small self residual
                M[i, 0] += 0.90
                M[i, i] += 0.05

    M = apply_causal_mask(M)
    return tokens, make_row_stochastic(M)
