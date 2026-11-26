def predict_attention_map(sentence: str, tokenizer):
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    if n == 0:
        return tokens, np.zeros((0, 0))

    doc = spacy_parse(sentence)
    fwd = align_tokens_to_spacy(sentence, tokens, tokenizer)   # model tok -> spaCy toks
    inv = align_spacy_to_tokens(sentence, tokens, tokenizer)   # spaCy tok -> model toks

    S = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        # 1) Attention-sink component: strong bias toward the first token
        S[i, 0] += 2.0
        # 2) Self-attention
        S[i, i] += 1.0
        # 3) Previous-token component
        if i > 0:
            S[i, i - 1] += 0.4
        # 4) Syntactic component: attend to the dependency head of the
        #    spaCy word(s) covered by this model token
        for si in fwd[i]:
            if si >= len(doc):
                continue
            h = doc[si].head.i
            if h == si or h >= len(inv):
                continue
            js = [j for j in inv[h] if j <= i]
            if js:
                for j in js:
                    S[i, j] += 0.8 / len(js)
        # 5) Repetition component: attend to earlier identical tokens
        for j in range(i):
            if tokens[j] == tokens[i]:
                S[i, j] += 0.3

        # --- Special-case handler: sink-dominated function/punctuation rows ---
        # Fires only when the model token aligns to function-word or punctuation
        # spaCy tokens. For these rows the head puts most mass on the sink
        # (token 0) and almost none on the token itself. All other rows are
        # left exactly as the original code computes them.
        if i > 0 and fwd[i]:
            sink_pos = {"DET", "ADP", "PUNCT", "PRON", "AUX", "CCONJ", "SCONJ", "PART"}
            aligned = [doc[si] for si in fwd[i] if si < len(doc)]
            if aligned and all(w.pos_ in sink_pos for w in aligned):
                S[i, 0] += 4.0          # strengthen sink bias for these rows
                S[i, i] *= 0.05         # suppress self-attention on these rows

    S = apply_causal_mask(S)
    S = make_row_stochastic(S)
    return tokens, S
