def predict_attention_map(sentence: str, tokenizer):
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)

    def norm(t):
        return t.replace("\u2581", "").strip().lower()

    M = np.zeros((n, n), dtype=np.float64)

    # Baseline: most positions act as an attention sink on the first token,
    # with a small diffuse component over the causal prefix.
    for i in range(n):
        M[i, 0] += 0.9
        M[i, : i + 1] += 0.1 / (i + 1)

    # Retrieval rule: the final query token looks up the item whose earlier
    # clause "... <noun> is in Box X" matches the queried box label X, where X
    # is the token just before the final "contains" (or last non-final token).
    q = None
    for idx in range(n - 1, -1, -1):
        if norm(tokens[idx]) == "contains":
            q = idx
            break

    if q is not None and q >= 2 and n >= 2:
        letter = norm(tokens[q - 1])
        query_row = n - 1
        target = None
        # Find most recent earlier "Box <letter>" occurrence before the query.
        for k in range(q - 3, 0, -1):
            if norm(tokens[k]) == letter and norm(tokens[k - 1]) == "box":
                target = k
                break

        if target is not None:
            # Walk back from "in" and "is" to the subject noun phrase.
            j = target - 2  # expected position of "in"
            noun_end = j - 2  # expected position of the noun before "is"
            if j - 1 >= 0 and norm(tokens[j - 1]) == "is" and noun_end >= 1:
                start = noun_end
                while start - 1 >= 1 and norm(tokens[start - 1]) not in (",", "the"):
                    start -= 1
                span = list(range(start, noun_end + 1))
                row = np.zeros(n)
                row[0] = 0.25
                row[span] += 0.7 / len(span)
                row[: n] += 0.05 / n
                M[query_row] = row

    M = apply_causal_mask(M)
    M = make_row_stochastic(M)
    return tokens, M
