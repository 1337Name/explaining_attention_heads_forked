def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    if n == 0:
        return tokens, np.zeros((0, 0))

    def is_punct(t):
        s = t.replace("\u0120", "").replace("\u010a", "")
        return len(s) > 0 and all(c in ".,!?\"';:" for c in s)

    def is_content(t):
        s = t.replace("\u0120", "")
        return len(s) > 2 and s.isalpha()

    punct = [is_punct(t) for t in tokens]
    content = [is_content(t) for t in tokens]

    # Special-case handler: sentences opening with "Once" show a near-total
    # sink on token 0, with self-attention suppressed and content-retrieval
    # edges sharpened. Otherwise the original behavior is untouched.
    sink_mode = n > 1 and tokens[0].replace("\u0120", "") == "Once"
    sink_bonus = 2.0 if sink_mode else 0.0
    self_scale = 0.5 if sink_mode else 1.0
    retrieval_scale = 3.0 if sink_mode else 1.0

    M = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        # Strong sink on the first token (observed for "Once" across sentences)
        M[i, 0] += 0.35
        if sink_mode and i > 0:
            M[i, 0] += sink_bonus
        # Self-attention and previous-token attention
        M[i, i] += 0.20 * self_scale
        if i > 0:
            M[i, i - 1] += 0.10
        # Weak diffuse background over the causal prefix
        M[i, : i + 1] += 0.05 / (i + 1)

        for j in range(i + 1):
            # Sentence punctuation acts as a secondary sink / summary position
            if punct[j]:
                M[i, j] += 0.05
            # Content words attend to lexically/semantically related earlier content
            if content[i] and content[j] and j < i:
                sim = embedding_similarity(tokens, i, j, tokenizer)
                if sim > 0.4:
                    M[i, j] += 0.10 * sim * retrieval_scale

    M = apply_causal_mask(M)
    return tokens, make_row_stochastic(M)
