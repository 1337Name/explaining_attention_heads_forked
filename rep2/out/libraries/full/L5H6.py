def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    if n == 0:
        return tokens, np.zeros((0, 0))

    # Map model tokens to spaCy tokens and find syntactic heads
    doc = spacy_parse(sentence)
    fwd = align_tokens_to_spacy(sentence, tokens, tokenizer)

    scores = np.zeros((n, n), dtype=np.float64)

    for i in range(n):
        # Special-case regime detection (leaves all other weights untouched)
        # Later tokens: the head is dominated by the attention sink, and the
        # syntactic head-attention term is largely absent in the real pattern.
        sink_bonus = 0.0
        syn_scale = 1.0
        if i >= 3:
            sink_bonus = 3.0
            syn_scale = 0.25

        # 1) Attention-sink component: strong weight on first token
        scores[i, 0] += 1.0 + sink_bonus

        # 2) Previous-token component
        if i > 0:
            scores[i, i - 1] += 0.5
        # Position-2 pattern: the token right after the opening bigram
        # attends strongly to its immediate predecessor.
        if i == 2:
            scores[i, 1] += 1.0

        # 3) Weak self-attention
        scores[i, i] += 0.2

        # 4) Syntactic component: attend to the head word (if it precedes i)
        spacy_ids = fwd[i] if i < len(fwd) else []
        head_ids = set()
        for k in spacy_ids:
            if k < len(doc):
                h = doc[k].head.i
                if h not in spacy_ids:
                    head_ids.add(h)
        if head_ids:
            for j in range(i):
                covered = fwd[j] if j < len(fwd) else []
                if any(c in head_ids for c in covered):
                    scores[i, j] += 0.6 * syn_scale

    scores = apply_causal_mask(scores)
    return tokens, make_row_stochastic(scores)
