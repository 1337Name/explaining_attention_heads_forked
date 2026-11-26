def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    if n == 0:
        return tokens, np.zeros((0, 0))

    # Flag model tokens that overlap a spaCy noun / proper noun
    doc = spacy_parse(sentence)
    align = align_tokens_to_spacy(sentence, tokens, tokenizer)
    is_noun = np.zeros(n)
    for i, sids in enumerate(align):
        if any(doc[s].pos_ in ("NOUN", "PROPN") for s in sids if s < len(doc)):
            is_noun[i] = 1.0

    logits = np.full((n, n), -np.inf)
    for i in range(n):
        for j in range(i + 1):
            s = 0.0
            # Strong sink on the first token (dominant in all examples)
            if j == 0:
                s += 4.0
            # Self-attention component
            if j == i:
                s += 2.0
            elif j == i - 1:
                s += 0.5  # weak previous-token bias
            # Syntactic component: attend to nouns / subject referents
            if is_noun[j]:
                s += 1.0
                if is_noun[i]:
                    s += 0.5  # noun-to-noun linking

            # Special case: noun queries (content-word rows) send most of their
            # mass to the first-token sink and rarely attend to themselves.
            if is_noun[i]:
                if j == 0:
                    s += 2.0   # stronger sink for noun queries
                if j == i:
                    s -= 1.5   # suppress self-attention on nouns

            logits[i, j] = s

    # Softmax over the causal (finite) entries of each row
    row_max = np.max(np.where(np.isfinite(logits), logits, -np.inf), axis=1, keepdims=True)
    with np.errstate(over="ignore", invalid="ignore"):
        exp = np.where(np.isfinite(logits), np.exp(logits - row_max), 0.0)
    probs = exp / exp.sum(axis=1, keepdims=True)

    attn = make_row_stochastic(apply_causal_mask(probs))
    return tokens, attn
