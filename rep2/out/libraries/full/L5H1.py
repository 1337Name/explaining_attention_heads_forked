def predict_attention_map(sentence: str, tokenizer):
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    S = np.zeros((n, n), dtype=np.float64)

    # 1. Dominant pattern: attention sink on the first token
    S[:, 0] += 6.0

    # 1b. Special case: in longer contexts the real head sends nearly all
    #     attention to the sink, so reinforce it for deep positions only.
    for i in range(10, n):
        S[i, 0] += 1.0

    # 2. Self-attention and mild previous-token attention (unchanged)
    for i in range(n):
        S[i, i] += 1.5
        if i >= 1:
            S[i, i - 1] += 0.5

    # 3. Repeated words: the real head does not attend to distant earlier
    #    copies of the same token, so only keep the bonus for local repeats.
    lowered = [t.lower() for t in tokens]
    for i in range(n):
        for j in range(i):
            if lowered[j] == lowered[i] and (i - j) <= 3:
                S[i, j] += 2.0

    # 4. Syntactic component: modifiers attend to their spaCy head (unchanged)
    try:
        doc = spacy_parse(sentence)
        fwd = align_tokens_to_spacy(sentence, tokens, tokenizer)
        back = align_spacy_to_tokens(sentence, tokens, tokenizer)
        for i in range(n):
            for k in fwd[i]:
                if k >= len(doc):
                    continue
                tok = doc[k]
                if tok.dep_ in ("amod", "advmod", "det", "poss"):
                    h = tok.head.i
                    if h < len(back):
                        for j in back[h]:
                            if j < i:
                                S[i, j] += 3.0
    except Exception:
        pass

    # 5. Causal softmax-like weighting, then row-normalize (unchanged)
    W = np.exp(S - S.max())
    W = apply_causal_mask(W)
    attn = make_row_stochastic(W)
    return tokens, attn
