def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    if n == 0:
        return tokens, np.zeros((0, 0))

    # Per-model-token noun flag from spaCy alignment
    try:
        doc = _get_nlp()(sentence)
        align = align_tokens_to_spacy(sentence, tokens, tokenizer)
        is_noun = np.zeros(n, dtype=np.float64)
        is_verb_or_det = np.zeros(n, dtype=np.float64)
        for ti, sids in enumerate(align):
            for si in sids:
                if si < len(doc):
                    if doc[si].pos_ in ("NOUN", "PROPN"):
                        is_noun[ti] = 1.0
                    if doc[si].pos_ in ("VERB", "AUX", "DET", "PRON"):
                        is_verb_or_det[ti] = 1.0
    except Exception:
        is_noun = np.zeros(n, dtype=np.float64)
        is_verb_or_det = np.zeros(n, dtype=np.float64)

    M = np.full((n, n), -np.inf, dtype=np.float64)
    for i in range(n):
        for j in range(i + 1):
            logit = 0.0
            # Sink on the first token, strongest for early positions
            if j == 0:
                logit += 3.0 if i < 8 else 1.5
            # Self and previous-token attention
            if j == i:
                logit += 1.5
            elif j == i - 1:
                logit += 0.8
            # Attend to the most recent nouns, decaying with distance
            if is_noun[j] > 0:
                logit += 1.5 * np.exp(-(i - j) / 15.0)
            # Function words/verbs look back to nearby content nouns
            if is_verb_or_det[i] > 0 and is_noun[j] > 0:
                logit += 0.5

            # --- Special-case handler (fires only for the observed failure modes) ---
            # Later positions keep a strong sink on the first token (real head ~0.6-0.9)
            if i >= 8 and j == 0:
                logit += 2.5
            # Content nouns do not self-attend strongly in the real head
            if j == i and is_noun[i] > 0:
                logit -= 1.0

            M[i, j] = logit

    # Softmax over causal positions
    M = np.where(np.isfinite(M), M, -1e9)
    M = M - M.max(axis=1, keepdims=True)
    E = np.exp(M)
    E = apply_causal_mask(E)
    attn = make_row_stochastic(E)
    return tokens, attn
