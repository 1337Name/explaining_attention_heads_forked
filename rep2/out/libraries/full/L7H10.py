def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    if n == 0:
        return tokens, np.zeros((0, 0))

    # spaCy structure aligned to model tokens
    doc = spacy_parse(sentence)
    fwd = align_tokens_to_spacy(sentence, tokens, tokenizer)
    inv = align_spacy_to_tokens(sentence, tokens, tokenizer)
    doc_heads = [t.head.i for t in doc]
    doc_pos = [t.pos_ for t in doc]

    # For each model token i: model tokens covering the syntactic head of its spaCy word
    head_tok = [set() for _ in range(n)]
    for i in range(n):
        for si in fwd[i]:
            if si < len(doc_heads):
                h = doc_heads[si]
                if h < len(inv):
                    for tj in inv[h]:
                        if tj != i:
                            head_tok[i].add(tj)

    # Word-start index per token (for same-word subtoken attention)
    word_start = [0] * n
    for i in range(n):
        if i == 0 or tokens[i].startswith("\u0120"):
            word_start[i] = i
        else:
            word_start[i] = word_start[i - 1]

    # Content-word indicator per model token
    content = np.zeros(n)
    for i in range(n):
        pos_list = [doc_pos[si] for si in fwd[i] if si < len(doc_pos)]
        if any(p in ("NOUN", "PROPN", "VERB", "ADJ") for p in pos_list):
            content[i] = 1.0

    # Special-case detector: this head acts as a near-global first-token sink
    # on every non-initial row (observed real attention ~0.9-0.99 to token 0).
    sink_pattern = n > 1

    logits = np.full((n, n), -np.inf)
    for i in range(n):
        for j in range(i + 1):
            s = 0.0
            # Strong first-token sink
            if j == 0:
                s += 3.0
                # Added: sink-dominance boost when the sink pattern is detected
                if sink_pattern and i > 0:
                    s += 5.0
            # Self and immediate previous token
            if j == i:
                s += 1.5
            elif j == i - 1:
                s += 0.5
            # Same-word subtoken attention (e.g., 'bird' -> 'ie')
            if word_start[i] <= j < i and word_start[i] == word_start[j]:
                s += 3.0
            # Syntactic head attention
            if j in head_tok[i]:
                s += 2.0
            # Mild preference for content words as keys
            s += 0.5 * content[j]
            # Lexical/embedding relatives
            sim = embedding_similarity(tokens, i, j, tokenizer)
            s += 2.0 * max(0.0, sim)
            logits[i, j] = s

    # Row-wise softmax over the causal prefix
    attn = np.zeros((n, n))
    for i in range(n):
        row = logits[i, : i + 1]
        row = row - row.max()
        e = np.exp(row)
        attn[i, : i + 1] = e / e.sum()

    attn = apply_causal_mask(attn)
    attn = make_row_stochastic(attn)
    return tokens, attn
