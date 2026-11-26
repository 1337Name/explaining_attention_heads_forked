def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    if n == 0:
        return tokens, np.zeros((0, 0))

    # Coarse POS tag per model token (via spaCy alignment), with safe fallback
    try:
        doc = spacy_parse(sentence)
        al = align_tokens_to_spacy(sentence, tokens, tokenizer)
        pos = []
        for sids in al:
            tag = doc[sids[0]].pos_ if sids and sids[0] < len(doc) else "X"
            pos.append(tag)
    except Exception:
        pos = ["X"] * n

    noun_tags = ("NOUN", "PROPN")
    M = np.zeros((n, n), dtype=np.float64)

    # Special-case handler: the head behaves as a near-global sink on the first
    # token, and does not recall early nouns much. Fires only for longer
    # sentences whose first token is a word; otherwise the defaults are unchanged.
    sink_mode = n > 3 and tokens[0].lstrip("\u0120").isalpha()
    sink_bonus = 0.55 if sink_mode else 0.0
    noun_gain = 0.25 if sink_mode else 1.0

    for i in range(n):
        # Attention sink on first token
        M[i, 0] += 0.30
        if i > 0:
            M[i, 0] += sink_bonus
        # Self and previous-token positional bias
        M[i, i] += 0.10
        if i > 0:
            M[i, i - 1] += 0.10
        # Weak uniform floor over the causal prefix
        M[i, : i + 1] += 0.02

        # Entity / content recall: attend to earlier nouns, recency-weighted
        cands = [j for j in range(i) if pos[j] in noun_tags]
        if cands:
            weights = []
            for j in cands:
                w = 0.5 ** ((i - j) / 8.0)
                sim = embedding_similarity(tokens, i, j, tokenizer)
                w *= (1.0 + max(sim, 0.0))
                if tokens[j].lstrip("\u0120").lower() == tokens[i].lstrip("\u0120").lower():
                    w *= 3.0
                weights.append(w)
            total = sum(weights)
            if total > 0:
                for j, w in zip(cands, weights):
                    M[i, j] += noun_gain * 0.35 * w / total

    M = apply_causal_mask(M)
    return tokens, make_row_stochastic(M)
