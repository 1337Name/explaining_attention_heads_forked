def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    if n == 0:
        return tokens, np.zeros((0, 0))

    # Linguistic features from spaCy, aligned to model tokens
    try:
        doc = spacy_parse(sentence)
        aligned = align_tokens_to_spacy(sentence, tokens, tokenizer)
        pos = []
        for sids in aligned:
            if sids:
                pos.append(doc[sids[0]].pos_)
            else:
                pos.append("X")
    except Exception:
        pos = ["X"] * n

    def clean(t):
        return t.lstrip("\u0120").lstrip("Ġ").strip().lower()

    punct = set(".,!?;:\"'")
    S = np.zeros((n, n), dtype=np.float64)

    for i in range(n):
        # Sink on the first token (strongest for early tokens)
        S[i, 0] += 1.0 if i < 8 else 0.4
        # Self attention
        S[i, i] += 0.6
        # Previous-token attention
        if i > 0:
            S[i, i - 1] += 0.3

        ci = clean(tokens[i])

        # Punctuation attends to earlier punctuation (sentence boundaries)
        if ci in punct or tokens[i] in punct:
            for j in range(i):
                if clean(tokens[j]) in punct or tokens[j] in punct:
                    S[i, j] += 0.8

        # Repeated / semantically related content tokens (e.g., "the bug" -> "bug")
        if ci not in punct and len(ci) > 1:
            for j in range(i):
                cj = clean(tokens[j])
                if cj == ci:
                    S[i, j] += 2.0
                elif cj not in punct and len(cj) > 2 and embedding_similarity(tokens, i, j, tokenizer) > 0.6:
                    S[i, j] += 0.8

        # Determiners / adjectives attend to the nearest preceding noun
        if pos[i] in ("DET", "ADJ", "PRON"):
            for j in range(i - 1, -1, -1):
                if pos[j] in ("NOUN", "PROPN"):
                    S[i, j] += 1.2
                    break

        # Nouns attend to nearest preceding verb-ish/determiner context weakly
        if pos[i] in ("NOUN", "PROPN"):
            for j in range(i - 1, -1, -1):
                if pos[j] in ("DET", "ADJ"):
                    S[i, j] += 0.3
                    break

    S = apply_causal_mask(S)

    # Special case: this head acts as a strong first-token sink in running text.
    # Give the first token a fixed large share of every non-initial row, and
    # distribute the remaining mass over the other causal positions using the
    # original relative weights (self / repeats / syntax) so that structure is
    # preserved but its magnitude is reduced to match the observed pattern.
    if n > 1:
        sink_frac = 0.88
        rest = S.copy()
        rest[:, 0] = 0.0
        rest = make_row_stochastic(rest)  # rows >= 1 sum to 1 over j >= 1

        B = np.zeros((n, n), dtype=np.float64)
        B[0, 0] = 1.0
        B[1:, 0] = sink_frac
        B[1:, 1:] = (1.0 - sink_frac) * rest[1:, 1:]
        B = apply_causal_mask(B)
        A = make_row_stochastic(B)
        return tokens, A

    A = make_row_stochastic(S)
    return tokens, A
