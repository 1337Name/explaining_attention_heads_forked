def predict_attention_map(sentence: str, tokenizer):
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)

    def norm(t):
        return t.replace("\u2581", "").lower()

    norm_toks = [norm(t) for t in tokens]
    has_alnum = [any(ch.isalnum() for ch in t) for t in norm_toks]

    # Content-ness from spaCy (same idea as before).
    doc = spacy_parse(sentence)
    align = align_tokens_to_spacy(sentence, tokens, tokenizer)
    FUNCTION_POS = {"DET", "ADP", "AUX", "PART", "CCONJ", "SCONJ",
                    "PRON", "PUNCT", "SPACE"}
    is_content = []
    for i, sids in enumerate(align):
        ok = any(
            doc[k].pos_ not in FUNCTION_POS
            and any(ch.isalnum() for ch in doc[k].text)
            for k in sids
        )
        is_content.append(bool(ok and has_alnum[i]))

    SINK_BASE = 3.0          # log-strength of the first-token sink (plus log position)
    REPEAT_CONTENT = 3.5     # earlier identical content token
    REPEAT_FUNC = 0.5        # earlier identical function-like token (weak)
    IND_BASE = 1.5           # induction: an earlier token whose predecessor matches ours
    IND_CONTENT_EXTRA = 0.5  # extra when the matched predecessor is content

    mat = np.zeros((n, n), dtype=np.float64)
    if n > 0:
        mat[0, 0] = 1.0
    for i in range(1, n):
        L = np.log(max(i, 1))
        scores = np.zeros(i + 1, dtype=np.float64)
        scores[0] = SINK_BASE + L

        for j in range(1, i):  # strictly earlier tokens only (no self-bonus)
            s = 0.0
            # Repetition of an earlier identical alphanumeric token.
            if has_alnum[j] and has_alnum[i] and norm_toks[j] == norm_toks[i]:
                s += REPEAT_CONTENT if is_content[i] else REPEAT_FUNC
            # Induction: the token before j matches the token before i.
            if j >= 2 and i >= 2 and norm_toks[j - 1] == norm_toks[i - 1]:
                s += IND_BASE + (IND_CONTENT_EXTRA if is_content[j - 1] else 0.0)
            scores[j] = s

        row = scores - scores.max()
        e = np.exp(row)
        mat[i, : i + 1] = e / e.sum()

    mat = apply_causal_mask(mat)
    mat = make_row_stochastic(mat)
    return tokens, mat
