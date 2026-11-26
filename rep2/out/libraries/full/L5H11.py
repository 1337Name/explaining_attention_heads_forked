def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    if n == 0:
        return tokens, np.zeros((0, 0))

    # Normalized surface form (strip GPT-2 space marker, lowercase)
    norm = [t.replace("\u0120", "").lower() for t in tokens]
    punct = set(".,!?;:\"'")

    M = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        # Background: weak uniform attention over the causal prefix
        M[i, : i + 1] += 0.02

        # First-token sink: strong attention to the initial token
        if i > 0:
            M[i, 0] += 0.35

        # Self attention
        M[i, i] += 0.25

        # Previous-token attention (positional component)
        if i > 0:
            M[i, i - 1] += 0.10

        # Attend to the most recent earlier occurrence of the same token
        for j in range(i - 1, -1, -1):
            if norm[j] == norm[i] and norm[i] != "":
                M[i, j] += 0.30
                break

        # Punctuation tends to draw attention to the most recent punctuation
        if norm[i] in punct:
            for j in range(i - 1, -1, -1):
                if norm[j] in punct:
                    M[i, j] += 0.10
                    break

    # Special case: the head is dominated by a first-token sink. Real rows put
    # roughly 75% of their mass on token 0, and the non-sink positional,
    # self, and repeat edges are much weaker than the original predicts.
    # Only rows with at least two prior tokens are adjusted; all other
    # weights are left untouched.
    for i in range(2, n):
        M[i, 1 : i + 1] *= 0.35          # dampen non-sink edges
        rest = M[i, 1 : i + 1].sum()
        M[i, 0] = 3.0 * rest             # sink takes ~75% of the row

    M = apply_causal_mask(M)
    M = make_row_stochastic(M)
    return tokens, M
