def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    if n == 0:
        return tokens, np.zeros((0, 0))

    # Map each model token to a spaCy POS tag (first overlapping spaCy token)
    doc = _get_nlp()(sentence)
    align = align_tokens_to_spacy(sentence, tokens, tokenizer)
    content_set = {"NOUN", "PROPN", "VERB", "ADJ"}
    is_content = []
    for sids in align:
        if sids:
            is_content.append(doc[sids[0]].pos_ in content_set)
        else:
            is_content.append(False)

    # Normalized surface forms for repeat matching
    norm = [t.lstrip("\u0120").lower() for t in tokens]

    M = np.zeros((n, n), dtype=np.float64)
    last_content = None
    for i in range(n):
        # Self and first-token sink (original weights, with a content-word special case)
        if i > 0 and is_content[i]:
            # Content words rarely attend to themselves in the real head;
            # shift most of that self-weight onto the first-token sink.
            self_w = 0.05
            sink_w = 0.25 + 0.25
        else:
            self_w = 0.30
            sink_w = 0.25
        M[i, i] += self_w
        M[i, 0] += sink_w

        # Weak previous-token attention
        if i > 0:
            M[i, i - 1] += 0.10
        # Repeated-word attention (most recent matching earlier token)
        for j in range(i - 1, -1, -1):
            if j != i and norm[j] == norm[i] and norm[i] != "":
                M[i, j] += 0.20
                break
        # Function words attend to most recent content word
        if last_content is not None and last_content != i:
            weight = 0.10 if is_content[i] else 0.25
            M[i, last_content] += weight
        # Update most recent content word
        if is_content[i]:
            last_content = i

    M = apply_causal_mask(M)
    M = make_row_stochastic(M)
    return tokens, M
