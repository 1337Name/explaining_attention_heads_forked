def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    M = np.zeros((n, n), dtype=np.float64)

    # Index of the first occurrence of each token string
    first_idx = {}
    for j, t in enumerate(tokens):
        first_idx.setdefault(t, j)

    punct = set(list(".,!?;:'\"-"))

    def is_punct(t):
        core = t.replace("\u0120", "")
        return len(core) > 0 and all(c in punct for c in core)

    # Special-case handler: this head is dominated by self-attention and
    # does not sink onto the first token (except weakly on very early tokens).
    SELF_BOOST = 2.5

    for i in range(n):
        # Self-attention (diagonal)
        M[i, i] += 1.0
        # Attention-sink on the first token
        M[i, 0] += 0.6
        # Weak previous-token attention
        if i > 0:
            M[i, i - 1] += 0.2

        for j in range(i):
            # Same token identity: strongly favor the first occurrence,
            # weakly favor later occurrences
            if tokens[j] == tokens[i]:
                if first_idx[tokens[i]] == j:
                    M[i, j] += 1.5
                else:
                    M[i, j] += 0.5
            # Punctuation attends to earlier punctuation
            elif is_punct(tokens[i]) and is_punct(tokens[j]):
                M[i, j] += 0.3
            else:
                # Mild boost for embedding-similar tokens
                sim = embedding_similarity(tokens, i, j, tokenizer)
                if sim > 0.5:
                    M[i, j] += 0.3 * sim

        # Special case: for non-initial positions, remove the first-token sink
        # and concentrate mass on the self-edge (the observed dominant pattern).
        if i > 0:
            M[i, 0] = 0.0
            M[i, i] += SELF_BOOST

    M = apply_causal_mask(M)
    M = make_row_stochastic(M)
    return tokens, M
