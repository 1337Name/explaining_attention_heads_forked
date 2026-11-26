def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    M = np.zeros((n, n), dtype=np.float64)

    box_idx = [j for j, t in enumerate(tokens) if t.lstrip("\u2581") == "Box"]

    for i in range(n):
        row = np.zeros(n, dtype=np.float64)
        sink = 0.80
        row[0] += sink  # BOS sink dominates most rows

        # Repetition / entity lookup: attend to earlier occurrences of the same token
        prev = [j for j in range(1, i) if tokens[j] == tokens[i]]
        if prev:
            # Entity identifier right after a "Box" token: stronger lookup of
            # the earlier entity with the same identifier
            after_box = i > 0 and tokens[i - 1].lstrip("\u2581") == "Box"
            # Earlier occurrences that also followed "Box" are the most relevant
            prev_after_box = [j for j in prev if j > 0 and tokens[j - 1].lstrip("\u2581") == "Box"]
            if after_box and prev_after_box:
                row[0] -= 0.3  # shift some sink mass to the lookup
                for j in prev_after_box:
                    row[j] += 0.6 / len(prev_after_box)
            else:
                for j in prev:
                    row[j] += 0.15 / len(prev)

        # Mild attention to earlier "Box" tokens (entity-slot anchors)
        earlier_box = [j for j in box_idx if j < i]
        if earlier_box:
            for j in earlier_box:
                row[j] += 0.03 / len(earlier_box)

        # Self-attention fallback for the current token
        row[i] += 0.02

        # Keep only causal entries and normalize
        row = np.clip(row, 0.0, None)
        row[i + 1:] = 0.0
        if row.sum() <= 0:
            row[: i + 1] = 1.0 / (i + 1)
        M[i] = row

    M = apply_causal_mask(M)
    M = make_row_stochastic(M)
    return tokens, M
