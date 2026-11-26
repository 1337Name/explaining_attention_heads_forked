def predict_attention_map(sentence: str, tokenizer):
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    M = np.zeros((n, n), dtype=np.float64)
    if n == 0:
        return tokens, M
    clean = [t.replace("\u2581", "").strip() for t in tokens]

    # Generic baseline: the first token acts as a strong attention sink.
    # The remaining mass is small: a diffuse spread over causal positions,
    # plus faint weight on self and the previous token.
    for i in range(n):
        M[i, : i + 1] += 0.03 / (i + 1)
        M[i, 0] += 0.94
        M[i, i] += 0.02
        if i > 0:
            M[i, i - 1] += 0.01

    # Query key: the last short uppercase token (not the final position)
    # that also occurs earlier in the sentence (a repeated label/identifier).
    last = n - 1
    query = None
    for c in range(n - 2, 0, -1):
        s = clean[c]
        if 0 < len(s) <= 2 and s.isupper() and any(clean[k] == s for k in range(c)):
            query = c
            break

    target = None
    if query is not None:
        letter = clean[query]
        doc = spacy_parse(sentence)
        fwd = align_tokens_to_spacy(sentence, tokens, tokenizer)

        def subject_model_token(k):
            sidx = fwd[k]
            if not sidx:
                return None
            cur = doc[sidx[0]]
            steps = 0
            # climb the dependency tree to the governing verb/copula
            while cur.head.i != cur.i and cur.pos_ not in ("VERB", "AUX") and steps < 8:
                cur = cur.head
                steps += 1
            if cur.pos_ not in ("VERB", "AUX"):
                return None
            subj = [c for c in cur.children if c.dep_ in ("nsubj", "nsubjpass")]
            if not subj:
                return None
            sw = subj[0].i
            cands = [t for t in range(n) if sw in fwd[t] and t < query]
            return max(cands) if cands else None

        # Most recent earlier occurrence of the key whose clause yields a subject
        for k in range(query - 1, -1, -1):
            if clean[k] == letter:
                target = subject_model_token(k)
                if target is not None:
                    break

    # Retrieval at the final position: attend to the bound subject.
    if target is not None and target < last:
        M[last, :] = 0.0
        M[last, 0] += 0.26
        M[last, target] += 0.62
        M[last, last] += 0.06
        M[last, last - 1] += 0.06

    M = apply_causal_mask(M)
    M = make_row_stochastic(M)
    return tokens, M
