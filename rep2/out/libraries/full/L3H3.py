def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    doc = spacy_parse(sentence)
    align = align_tokens_to_spacy(sentence, tokens, tokenizer)
    punct_chars = set(".,!?;:\"'()-")

    def clean(t):
        return t.replace("\u0120", "").replace("\u010a", "").strip()

    is_punct = [clean(t) == "" or all(c in punct_chars for c in clean(t)) for t in tokens]
    M = np.zeros((n, n), dtype=np.float64)
    last_punct = None

    for i in range(n):
        # Attention sink on first token (stronger for content-bearing tokens)
        if is_punct[i]:
            M[i, 0] += 0.4
        else:
            M[i, 0] += 1.0

        # Self attention
        M[i, i] += 0.3

        # Previous-token attention
        if i > 0:
            M[i, i - 1] += 0.6

        # Syntactic component: attend to the most recent occurrence of the spaCy head
        ks = align[i]
        if ks and not is_punct[i]:
            h = doc[ks[0]].head.i
            cands = [j for j in range(i) if h in align[j]]
            if cands:
                M[i, cands[-1]] += 0.5

        # Punctuation attends to the previous punctuation mark (clause boundary)
        if is_punct[i]:
            if last_punct is not None:
                M[i, last_punct] += 0.4
            last_punct = i

    return tokens, make_row_stochastic(apply_causal_mask(M))
