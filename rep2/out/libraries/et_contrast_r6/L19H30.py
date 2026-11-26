def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    M = np.zeros((n, n), dtype=np.float64)

    # Baseline: most tokens dump attention onto the <s> sink; a little on self.
    for i in range(n):
        if i == 0:
            M[0, 0] = 1.0
        else:
            M[i, 0] = 0.9
            M[i, i] = 0.1

    # Retrieval behaviour at the final token: find the box label named in the
    # query (the last "Box X"), then attend to the subject noun of the earlier
    # clause "<noun> is in Box X" that uses the same label.
    boxes = [k for k, t in enumerate(tokens) if t.lstrip("\u2581") == "Box"]
    if len(boxes) >= 2 and n >= 2:
        b = boxes[-1]
        if b + 1 < n:
            letter = tokens[b + 1]
            subjects = []
            for c in boxes[:-1]:
                if c + 1 < n and tokens[c + 1] == letter and c - 3 >= 1:
                    # pattern: [subject] [is] [in] [Box] [letter]
                    if tokens[c - 1].lstrip("\u2581") == "in" and tokens[c - 2].lstrip("\u2581") == "is":
                        subjects.append(c - 3)
            if subjects:
                last = n - 1
                M[last, :] = 0.0
                M[last, 0] = 0.6
                for s in subjects:
                    M[last, s] += 0.4 / len(subjects)
                M[last, last] += 0.0

    M = apply_causal_mask(M)
    M = make_row_stochastic(M)
    return tokens, M
