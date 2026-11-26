def predict_attention_map(sentence: str, tokenizer):
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    M = np.zeros((n, n), dtype=np.float64)

    # Surface form: strip BPE space marker, lowercase
    words = [t.replace("\u0120", "").strip().lower() for t in tokens]

    # Content-word flag from spaCy (alphabetic, not a stopword, not punctuation)
    doc = spacy_parse(sentence)
    aligned = align_tokens_to_spacy(sentence, tokens, tokenizer)
    content = []
    for sids in aligned:
        if sids:
            w = doc[sids[0]]
            content.append(bool(w.is_alpha and not w.is_stop and not w.is_punct))
        else:
            content.append(False)

    for i in range(n):
        if i == 0:
            M[0, 0] = 1.0  # attention sink on the first token
            continue

        # Induction: a repeated content word attends to the token that
        # followed its most recent earlier occurrence (plus the sink).
        prev = None
        if content[i] and words[i]:
            for j in range(i - 1, -1, -1):
                if words[j] == words[i]:
                    prev = j
                    break

        if prev is not None:
            M[i, 0] += 0.45
            M[i, prev + 1] += 0.45
            M[i, i] += 0.05
        else:
            # Default: almost all mass on the sink, a little on self and
            # the previous token.
            M[i, 0] += 0.93
            M[i, i] += 0.03
            M[i, i - 1] += 0.02

    M = apply_causal_mask(M)
    M = make_row_stochastic(M)
    return tokens, M
