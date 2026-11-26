def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    doc = spacy_parse(sentence)
    align = align_tokens_to_spacy(sentence, tokens, tokenizer)

    W = np.zeros((n, n), dtype=np.float64)
    # Record repeat/similarity edges separately so they can be suppressed later
    REP = np.zeros((n, n), dtype=np.float64)

    # Pre-compute content-word flags and lemmas per model token
    def sp_info(k):
        if not align[k]:
            return None
        return doc[align[k][0]]

    for i in range(n):
        # 1) Attention-sink on the first token (dominant in examples)
        W[i, 0] += 1.0

        # 2) Weak positional components: self and previous token
        W[i, i] += 0.15
        if i > 0:
            W[i, i - 1] += 0.08

        tok = sp_info(i)
        if tok is None:
            continue

        # 3) Syntactic: modifiers/determiners/pronouns attend to their head word
        if tok.pos_ in ("DET", "ADJ", "ADV", "PRON", "NUM", "PART") or tok.dep_ in ("amod", "poss", "det", "compound"):
            hi = tok.head.i
            if hi != tok.i:
                cands = [j for j in range(i + 1) if hi in align[j] and j != i]
                if cands:
                    j = cands[-1]
                    W[i, j] += 2.0

        # 4) Content words: attend to earlier tokens of same lemma / similar embedding
        if tok.pos_ in ("NOUN", "PROPN", "VERB", "ADJ"):
            for j in range(i):
                other = sp_info(j)
                if other is None:
                    continue
                sim = embedding_similarity(tokens, i, j, tokenizer)
                same = (other.lemma_ == tok.lemma_)
                if same and j != i:
                    W[i, j] += 1.0
                    REP[i, j] += 1.0
                elif sim > 0.3:
                    W[i, j] += 0.5 * sim
                    REP[i, j] += 0.5 * sim

        # 5) Nouns and verbs pull toward earlier nouns (topic words, e.g. river/bridge)
        if tok.pos_ in ("NOUN", "PROPN"):
            for j in range(i):
                other = sp_info(j)
                if other is not None and other.pos_ in ("NOUN", "PROPN") and j != i:
                    W[i, j] += 0.1

    # --- Added correction 1: repeat suppression ---
    # Real heads rarely attend to earlier same-lemma / near-duplicate tokens,
    # so remove most of the repeat-driven mass (keeping a small residual).
    W = W - 0.8 * REP

    # --- Added correction 2: sink boost ---
    # Non-initial tokens send most of their attention to the first token.
    for i in range(1, n):
        W[i, 0] += 1.5

    # Small uniform causal floor for smoothness
    for i in range(n):
        W[i, : i + 1] += 0.01

    W = apply_causal_mask(W)
    W = make_row_stochastic(W)
    return tokens, W
