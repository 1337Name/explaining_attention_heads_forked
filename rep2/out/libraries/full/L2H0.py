def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    func_words = {
        "to", "for", "of", "with", "from", "in", "on", "and", "by", "a",
        "an", "the", "upon", "without", "at", "into", "as", "that", "was",
    }
    # Words after which the head does NOT boost the previous token (observed
    # over-prediction after determiners / copula).
    no_boost_prev = {"a", "an", "the", "was"}
    clean = [t.replace("\u0120", "").replace("Ċ", "").strip().lower() for t in tokens]

    # Syntactic alignment: spaCy head of each model token (used for a small
    # extra head-attention term, only where a head lies earlier in the text).
    try:
        doc = _get_nlp()(sentence)
        fwd = align_tokens_to_spacy(sentence, tokens, tokenizer)
        head_of_model = []
        for sids in fwd:
            if sids:
                head_of_model.append(doc[sids[0]].head.i)
            else:
                head_of_model.append(None)
    except Exception:
        head_of_model = [None] * n

    m = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        # Uniform causal baseline
        m[i, : i + 1] += 0.05 / (i + 1)
        # Attention sink on first token
        m[i, 0] += 0.30
        # Self-attention
        m[i, i] += 0.15
        if i > 0:
            # Previous-token attention
            m[i, i - 1] += 0.25
            if clean[i - 1] in func_words and clean[i - 1] not in no_boost_prev:
                m[i, i - 1] += 0.15
            elif clean[i - 1] in no_boost_prev:
                # Special case: after determiner/copula, the head instead
                # sends that mass back to the sink (early-token pattern).
                m[i, 0] += 0.15
            # Attend back to the most recent function word within a short window
            for j in range(i - 1, max(-1, i - 5), -1):
                if clean[j] in func_words:
                    m[i, j] += 0.10
                    break

            # Special case: syntactic head attention. If the spaCy head of this
            # token is an earlier model token, attend to its last occurrence.
            h = head_of_model[i]
            if h is not None and h < i:
                target = None
                for j in range(i - 1, -1, -1):
                    if head_of_model[j] is not None and fwd[j] and h in fwd[j]:
                        target = j
                        break
                if target is not None:
                    m[i, target] += 0.10

    m = apply_causal_mask(m)
    m = make_row_stochastic(m)
    return tokens, m
