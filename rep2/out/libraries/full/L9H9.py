def predict_attention_map(sentence: str, tokenizer):
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    doc = spacy_parse(sentence)
    align = align_tokens_to_spacy(sentence, tokens, tokenizer)

    # Per-token features
    clean = [t.replace("\u0120", "").replace("##", "").lower() for t in tokens]
    is_noun = np.zeros(n, dtype=bool)
    is_det_pron = np.zeros(n, dtype=bool)
    is_punct = np.zeros(n, dtype=bool)
    det_pron_words = {"the", "a", "an", "she", "he", "it", "her", "his",
                      "they", "their", "its", "this", "that", "my", "your"}
    for i in range(n):
        spacy_ids = align[i] if i < len(align) else []
        pos_tags = [doc[k].pos_ for k in spacy_ids if k < len(doc)]
        if any(p in ("NOUN", "PROPN") for p in pos_tags):
            is_noun[i] = True
        if any(p in ("DET", "PRON") for p in pos_tags) or clean[i] in det_pron_words:
            is_det_pron[i] = True
        if clean[i] and all(not c.isalnum() for c in clean[i]):
            is_punct[i] = True

    M = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        # Attention sink on first token and self-attention
        M[i, 0] += 0.30
        M[i, i] += 0.20
        # Weak previous-token bias
        if i > 0:
            M[i, i - 1] += 0.05

        # Repetition / coreference: only nouns attend to earlier copies
        # (repeated function words and punctuation showed no real copying)
        if is_noun[i] and not is_punct[i] and len(clean[i]) > 2:
            for j in range(i):
                if clean[j] == clean[i]:
                    M[i, j] += 0.50

        # Determiners/pronouns attend to the most recent earlier noun
        prev_nouns = [j for j in range(i) if is_noun[j]]
        if prev_nouns:
            last_noun = prev_nouns[-1]
            if is_det_pron[i]:
                M[i, last_noun] += 0.60
            elif is_noun[i]:
                M[i, last_noun] += 0.20

        # Punctuation mostly sinks to self/first token (already covered)
        if is_punct[i]:
            M[i, i] += 0.10

        # Special-case handler: the head mostly dumps attention on the first token
        if is_punct[i]:
            # Punctuation goes almost entirely to the first token, not to itself
            M[i, :] = 0.0
            M[i, 0] = 0.80
        elif not is_det_pron[i] and not is_noun[i]:
            # Ordinary (verb/adjective/function) tokens: strong sink on first token
            M[i, 0] += 1.00

    M = apply_causal_mask(M)
    M = make_row_stochastic(M)
    return tokens, M
