def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    if n == 0:
        return tokens, np.zeros((0, 0))

    doc = _get_nlp()(sentence)
    aligned = align_tokens_to_spacy(sentence, tokens, tokenizer)

    # Per-model-token linguistic features
    keys, is_noun, is_func = [], [], []
    for i, t in enumerate(tokens):
        word = t.lstrip("\u0120").lower()
        keys.append(word)
        pos_tags = [doc[k].pos_ for k in aligned[i] if k < len(doc)]
        is_noun.append(any(p in ("NOUN", "PROPN") for p in pos_tags))
        is_func.append(
            any(p in ("DET", "PRON", "ADJ") for p in pos_tags)
            or word in ("the", "it", "she", "he", "they", "her", "his")
        )

    # How often each noun recurs in the passage (protagonist signal)
    noun_freq = {}
    for i in range(n):
        if is_noun[i] and keys[i]:
            noun_freq[keys[i]] = noun_freq.get(keys[i], 0) + 1

    M = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        # Attention sink on the first token
        M[i, 0] += 0.3 if i > 0 else 1.0
        # Self and previous-token baseline
        M[i, i] += 0.2
        if i > 0:
            M[i, i - 1] += 0.05

        for j in range(1, i):
            if not is_noun[j] or not keys[j]:
                continue
            if keys[j] == keys[i] and is_noun[i]:
                # Noun repeats its earlier mention
                M[i, j] += 1.0
            elif is_func[i]:
                # Determiners/pronouns/adjectives track recurring nouns
                f = noun_freq.get(keys[j], 1)
                if f >= 2:
                    M[i, j] += 0.4 * min(f, 4) / 4.0
                else:
                    M[i, j] += 0.05
            else:
                # Weak attention to earlier nouns otherwise
                M[i, j] += 0.02

        # Small uniform causal floor
        M[i, : i + 1] += 0.01

    # --- Special-case handler: sink-dominant head with weak noun-repeat edges ---
    for i in range(1, n):
        # Repeated-noun edges are far weaker in the real head than the baseline predicts
        if is_noun[i] and keys[i]:
            for j in range(1, i):
                if is_noun[j] and keys[j] == keys[i]:
                    M[i, j] *= 0.1
        # Route most of the row's mass to the first token (attention sink)
        rest = M[i, 1 : i + 1].sum()
        M[i, 0] = 0.3 + 4.0 * rest

    M = apply_causal_mask(M)
    M = make_row_stochastic(M)
    return tokens, M
