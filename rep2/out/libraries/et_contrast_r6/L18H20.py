def predict_attention_map(sentence: str, tokenizer):
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    M = np.zeros((n, n), dtype=np.float64)

    # Default behaviour: strong attention sink on the first token, small
    # weight on the previous token and on self.
    for i in range(n):
        if i == 0:
            M[i, 0] = 1.0
            continue
        M[i, 0] = 0.90
        M[i, i - 1] += 0.05
        M[i, i] += 0.02
        # Spread the remaining mass uniformly over earlier tokens.
        rest = 1.0 - M[i].sum()
        if rest > 0:
            M[i, : i + 1] += rest / (i + 1)

    # Retrieval-like behaviour on the query tail "Box X contains the":
    # find the earlier "is in Box X" with the same box label and send
    # part of the final-token attention to the item noun before "is".
    clean = [t.replace("\u2581", "") for t in tokens]
    if n >= 4 and clean[-1].lower() in ("the", "") and clean[-2].lower().startswith("contain"):
        label = tokens[-4] if clean[-4].lower() == "box" else None
        target = None
        if clean[-4].lower() == "box":
            label_tok = clean[-3]
            for k in range(n - 5, 3, -1):
                if clean[k] == label_tok and clean[k - 1].lower() == "box" \
                        and clean[k - 2].lower() == "in" and clean[k - 3].lower() == "is":
                    target = k - 4
                    break
        if target is not None and target >= 1:
            i = n - 1
            row = np.zeros(n)
            row[0] = 0.40
            row[target] = 0.50
            row[i - 1] = 0.05
            row[i] = 0.05
            M[i] = row

    M = apply_causal_mask(M)
    M = make_row_stochastic(M)
    return tokens, M
