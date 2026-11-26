def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    if n == 0:
        return tokens, np.zeros((0, 0))

    clean = [t.lstrip("\u0120").strip() for t in tokens]

    # Identify proper nouns (names) via spaCy alignment, with a capitalization fallback
    try:
        doc = _get_nlp()(sentence)
        aligned = align_tokens_to_spacy(sentence, tokens, tokenizer)
        is_name = [any(doc[k].pos_ == "PROPN" for k in s if k < len(doc))
                   for s in aligned]
    except Exception:
        is_name = [bool(c) and c[:1].isupper() for c in clean]
    is_name = [bool(is_name[i]) and i > 0 and clean[i] != "" for i in range(n)]

    names = [j for j in range(n) if is_name[j]]
    name_trigger = {"to", "give", "gave", "gives", "decided", "giving"}

    M = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        # Attention sink on first token (punctuation and names favour it more)
        sink = 0.30 if (clean[i] in {",", "."} or is_name[i]) else 0.20
        M[i, 0] += sink
        # Self-attention
        M[i, i] += 0.12
        # Weak previous-token attention
        if i > 0:
            M[i, i - 1] += 0.05

        prev_names = [j for j in names if j <= i]
        if prev_names:
            last = prev_names[-1]
            if clean[i].lower() in name_trigger:
                # Verb / "to" tokens track the most recent name strongly
                M[i, last] += 0.35
                # ...and the other earlier names more weakly
                for j in prev_names:
                    if clean[j] != clean[last]:
                        M[i, j] += 0.15
            elif is_name[i]:
                # Names attend to the previous mention of a name
                M[i, last] += 0.08
            else:
                M[i, last] += 0.02

    # --- Special case: sentences containing names are sink-dominated ---
    if names:
        for i in range(1, n):
            M[i, i] *= 0.2
            if clean[i].lower() not in name_trigger:
                M[i, 0] += 0.60

    # --- Refinement for name sentences (only fires when names are present) ---
    if names:
        for i in range(1, n):
            if clean[i].lower() in name_trigger:
                M[i, 0] += 0.45
                for j in names:
                    if 0 < j <= i:
                        M[i, j] *= 0.7
            else:
                M[i, 0] -= 0.15
                if not is_name[i]:
                    for j in names:
                        if 0 < j < i:
                            M[i, j] += 0.04

    # --- Added handler: "X and Y ..." name-pair sentences ---
    # Pattern missed by the base code: after the first name pair, tokens
    # split their sink mass between the first token and the conjunction
    # "and" that joins the names; punctuation/names over-commit to the sink.
    if names:
        conj = None
        for k in range(names[0] + 1, n):
            if clean[k].lower() == "and":
                conj = k
                break
        if conj is not None:
            for i in range(conj + 1, n):
                if clean[i].lower() in name_trigger:
                    # Trigger tokens under-commit to the first token
                    M[i, 0] += 0.15
                elif is_name[i] or clean[i] in {",", "."}:
                    # Names / punctuation over-predict the sink: damp it and
                    # route the freed mass to the conjunction
                    M[i, 0] *= 0.7
                    M[i, conj] += 0.08
                else:
                    # Function/content tokens under-predict the sink and
                    # attend diffusely to the conjunction
                    M[i, 0] += 0.08
                    M[i, conj] += 0.05

    M = apply_causal_mask(M)
    return tokens, make_row_stochastic(M)
