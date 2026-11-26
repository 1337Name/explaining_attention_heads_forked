def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    logits = np.full((n, n), -np.inf, dtype=np.float64)

    # Content-word flags from spaCy (nouns, verbs, adjectives), aligned to model tokens
    content = np.zeros(n)
    try:
        doc = _get_nlp()(sentence)
        aligned = align_tokens_to_spacy(sentence, tokens, tokenizer)
        for ti, sids in enumerate(aligned):
            if any(doc[s].pos_ in ("NOUN", "PROPN", "VERB", "ADJ") for s in sids):
                content[ti] = 1.0
    except Exception:
        pass

    for i in range(n):
        for j in range(i + 1):
            s = 0.0
            # Strong attention sink on the first token, especially for early positions
            if j == 0:
                s += 3.0 + (3.0 if i < 4 else 0.0)
            # Self-attention diagonal
            if j == i:
                s += 2.0
            # Weak previous-token bias
            if j == i - 1:
                s += 0.5
            # Repeated tokens (e.g., 'Max'->'Max', 'frog'->'frog')
            if j < i and tokens[j] == tokens[i]:
                s += 1.5
            # Semantic/morphological relatives in embedding space
            if j < i:
                s += 1.0 * max(0.0, embedding_similarity(tokens, i, j, tokenizer))
            # Mild preference for content words as keys
            s += 0.4 * content[j]
            logits[i, j] = s

    # Softmax over the causal window
    attn = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        row = logits[i, : i + 1]
        row = row - row.max()
        e = np.exp(row)
        attn[i, : i + 1] = e / e.sum()

    attn = apply_causal_mask(attn)
    attn = make_row_stochastic(attn)
    return tokens, attn
