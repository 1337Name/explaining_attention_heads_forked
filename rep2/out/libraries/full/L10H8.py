def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    if n == 0:
        return tokens, np.zeros((0, 0))

    # Linguistic features via spaCy alignment
    aligned = align_tokens_to_spacy(sentence, tokens, tokenizer)
    doc = _get_nlp()(sentence)
    pos = []
    for sids in aligned:
        if sids:
            pos.append(doc[sids[0]].pos_)
        else:
            pos.append("X")

    clean = [t.lstrip("\u0120").lower() for t in tokens]
    is_noun = [p in ("NOUN", "PROPN", "PRON") for p in pos]
    # Determiners select true head nouns only (not pronouns such as "there", "it", "my")
    is_head_noun = [p in ("NOUN", "PROPN") for p in pos]
    is_det = [c in ("the", "a", "an") for c in clean]
    is_sent_start = [True] + [clean[i - 1] in (".", "!", "?") for i in range(1, n)]
    is_punct = [c in (".", ",", "!", "?") for c in clean]

    # Special case: this head behaves as a strong attention sink on the first
    # token for nearly every query position (real mass ~0.8-0.95 on token 0).
    SINK_BOOST = 4.0

    M = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        # Attention sink on the first token, strongest early in the text
        M[i, 0] += 0.6 + 0.4 * np.exp(-i / 6.0)

        # Self attention
        M[i, i] += 0.4

        # Previous token
        if i > 0:
            M[i, i - 1] += 0.15

        # Determiners attend to the most recent head noun
        if is_det[i]:
            for j in range(i - 1, -1, -1):
                if is_head_noun[j]:
                    M[i, j] += 1.2
                    break

        # Sentence-initial tokens attend to the previous sentence opener
        if is_sent_start[i] and i > 0:
            prev_starts = [j for j in range(i - 1) if is_sent_start[j]]
            if prev_starts:
                M[i, prev_starts[-1]] += 0.6

        # Punctuation attends to the most recent sentence opener
        if is_punct[i] and clean[i] == "." and i > 0:
            starts = [j for j in range(i) if is_sent_start[j]]
            if starts:
                M[i, starts[-1]] += 0.3

        # Pronouns and nouns attend to earlier same-type / related tokens
        if is_noun[i]:
            for j in range(i):
                if is_noun[j] and j != i:
                    sim = embedding_similarity(tokens, i, j, tokenizer)
                    if sim > 0.3 or clean[i] == clean[j]:
                        M[i, j] += 0.5 * max(sim, 0.3)

        # Verbs weakly attend to the nearest preceding noun (subject)
        if pos[i] in ("VERB", "AUX"):
            for j in range(i - 1, -1, -1):
                if is_noun[j]:
                    M[i, j] += 0.3
                    break

        # Small diffuse background over the causal window
        M[i, : i + 1] += 0.02

        # Special case: dominant sink on the first token for all non-initial queries
        if i > 0:
            M[i, 0] += SINK_BOOST

    M = apply_causal_mask(M)
    M = make_row_stochastic(M)
    return tokens, M
