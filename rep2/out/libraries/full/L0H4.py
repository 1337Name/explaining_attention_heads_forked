def predict_attention_map(sentence: str, tokenizer):
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    if n == 0:
        return tokens, np.zeros((0, 0))

    # spaCy POS per model token
    doc = spacy_parse(sentence)
    fwd = align_tokens_to_spacy(sentence, tokens, tokenizer)
    pos = []
    for sids in fwd:
        tags = [doc[k].pos_ for k in sids if k < len(doc)]
        pos.append(tags[0] if tags else "X")

    def clean(t):
        return t.lstrip("\u0120").lstrip("#").strip()

    verb_like = {"VERB", "AUX"}
    func_like = {"DET", "ADP", "PART", "AUX", "PRON", "CCONJ", "SCONJ"}
    punct_like = {"PUNCT", "SYM"}

    # Sentence-start positions: token 0 and tokens right after sentence-final punctuation
    starts = [0]
    for j in range(1, n):
        if clean(tokens[j - 1]) in {".", "!", "?"}:
            starts.append(j)

    L = np.full((n, n), -np.inf)
    for i in range(n):
        ci = clean(tokens[i])
        is_punct = pos[i] in punct_like or (ci and not any(c.isalnum() for c in ci))
        is_func = pos[i] in func_like
        is_content = not is_punct and not is_func

        for j in range(i + 1):
            score = 0.0
            cj = clean(tokens[j])

            # First-token sink
            if j == 0 and i > 0:
                score += 2.0

            # Self attention (content tokens stronger)
            if j == i:
                score += 1.5 if is_content else 0.6

            # Repeated identical token earlier in text
            if j < i and ci and ci == cj:
                score += 2.0

            # Previous-token bias
            if j == i - 1:
                score += 0.8

            # Function/content words -> nearest preceding verb
            if (is_func or ci == "to") and pos[j] in verb_like:
                # only the nearest verb gets the bonus
                nearer_verb = any(pos[k] in verb_like for k in range(j + 1, i + 1))
                if not nearer_verb:
                    score += 1.5

            # Punctuation -> sentence-start token
            if is_punct and j in starts and j != i:
                score += 1.0

            # --- Special case: content-word queries ---
            # Content tokens strongly attend to themselves and largely
            # ignore the first-token sink.
            if is_content:
                if j == i:
                    score += 3.0   # strengthen content self-attention
                if j == 0 and i > 0:
                    score -= 1.5   # weaken sink for content queries

            # Mild recency decay
            score -= 0.05 * (i - j)

            L[i, j] = score

    # Softmax over causal positions
    M = np.zeros((n, n))
    for i in range(n):
        row = L[i, : i + 1]
        row = row - row.max()
        e = np.exp(row)
        M[i, : i + 1] = e / e.sum()

    M = apply_causal_mask(M)
    M = make_row_stochastic(M)
    return tokens, M
