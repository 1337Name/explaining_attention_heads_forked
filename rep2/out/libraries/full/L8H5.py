def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    if n == 0:
        return tokens, np.zeros((0, 0))

    # Coarse POS per model token via spaCy alignment
    doc = spacy_parse(sentence)
    align = align_tokens_to_spacy(sentence, tokens, tokenizer)
    pos = []
    for sids in align:
        pos.append(doc[sids[0]].pos_ if sids and sids[0] < len(doc) else "X")

    content_pos = {"VERB", "NOUN", "ADJ", "PROPN", "ADV"}
    M = np.zeros((n, n), dtype=np.float64)

    for i in range(n):
        # 1) Attention sink on the first token (stronger after sentence ends)
        M[i, 0] += 2.0
        if tokens[i].strip() in (".", "Ċ", "ĊĊ") or tokens[i].endswith("."):
            M[i, 0] += 1.0

        # 2) Local positional bias: previous token and self
        if i > 0:
            M[i, i - 1] += 1.0
        M[i, i] += 0.5

        for j in range(i + 1):
            if j == 0 or j == i - 1 or j == i:
                continue
            # 3) Lexical / embedding-level repetition
            sim = embedding_similarity(tokens, i, j, tokenizer)
            if sim > 0.4:
                M[i, j] += sim
            # 4) Syntactic parallelism: content words to earlier same-POS words
            if pos[i] == pos[j] and pos[i] in content_pos:
                M[i, j] += 0.3 / (1 + 0.1 * (i - j))

    M = apply_causal_mask(M)
    return tokens, make_row_stochastic(M)
