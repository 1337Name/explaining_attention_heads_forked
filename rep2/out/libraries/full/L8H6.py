def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    if n == 0:
        return tokens, np.zeros((0, 0))

    # Map each model token to a coarse spaCy POS tag
    doc = spacy_parse(sentence)
    aligned = align_tokens_to_spacy(sentence, tokens, tokenizer)
    pos = []
    for sids in aligned:
        if sids:
            pos.append(doc[sids[0]].pos_)
        else:
            pos.append("X")

    M = np.zeros((n, n), dtype=np.float64)
    last_verb = -1
    last_content = -1
    for i in range(n):
        # Attention sink on first token (dominant in examples)
        if i > 0:
            M[i, 0] += 0.45
        else:
            M[i, 0] += 1.0

        # Previous-token bias
        if i > 0:
            M[i, i - 1] += 0.20

        # Self-attention, small
        M[i, i] += 0.05

        # Syntactic links: conjunctions/punctuation look back to last verb,
        # content words look back to last content word / verb
        if pos[i] in ("CCONJ", "SCONJ", "PUNCT", "PART"):
            if last_verb >= 0:
                M[i, last_verb] += 0.25
        elif pos[i] in ("PRON", "DET", "ADP"):
            if last_verb >= 0:
                M[i, last_verb] += 0.08
        elif pos[i] in ("VERB", "AUX"):
            if last_content >= 0:
                M[i, last_content] += 0.10

        # Diffuse causal background
        M[i, : i + 1] += 0.05 / (i + 1)

        # Update running state
        if pos[i] in ("VERB", "AUX"):
            last_verb = i
        if pos[i] in ("VERB", "NOUN", "PROPN", "ADJ", "ADV"):
            last_content = i

    # --- Special-case handler (added) ---
    # 1) Real attention in this head is dominated by the first-token sink for
    #    nearly every query row, so strengthen the sink for rows after the first.
    # 2) Content words that have a spaCy syntactic head earlier in the sentence
    #    (modifier -> head, e.g. "beautiful" -> "lake") attend to that head.
    inv = align_spacy_to_tokens(sentence, tokens, tokenizer)
    for i in range(1, n):
        M[i, 0] += 1.5
        if pos[i] in ("ADJ", "NOUN", "PROPN", "VERB", "ADV", "AUX") and aligned[i]:
            sid = aligned[i][0]
            head_sid = doc[sid].head.i
            if head_sid != sid and inv[head_sid]:
                j = min(inv[head_sid])
                if 0 <= j < i:
                    M[i, j] += 0.35

    M = apply_causal_mask(M)
    M = make_row_stochastic(M)
    return tokens, M
