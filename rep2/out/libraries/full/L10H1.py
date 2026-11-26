def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    if n == 0:
        return tokens, np.zeros((0, 0))

    doc = spacy_parse(sentence)
    tok2sp = align_tokens_to_spacy(sentence, tokens, tokenizer)
    sp2tok = align_spacy_to_tokens(sentence, tokens, tokenizer)

    # Per-model-token POS, lemma, and syntactic head (as model-token index)
    pos = ["X"] * n
    lemma = [""] * n
    for i in range(n):
        if tok2sp[i]:
            w = doc[tok2sp[i][0]]
            pos[i] = w.pos_
            lemma[i] = w.lemma_.lower()

    head_idx = [None] * n
    for i in range(n):
        if not tok2sp[i]:
            continue
        w = doc[tok2sp[i][0]]
        h = w.head
        if h.i != w.i and sp2tok and h.i < len(sp2tok) and sp2tok[h.i]:
            head_idx[i] = sp2tok[h.i][0]

    # Salience of nouns: how often their lemma recurs (protagonist/key object)
    freq = {}
    for i in range(n):
        if pos[i] in ("NOUN", "PROPN"):
            freq[lemma[i]] = freq.get(lemma[i], 0) + 1

    noun_like = ("NOUN", "PROPN")
    modifier_like = ("DET", "ADJ", "ADV", "VERB", "ADP", "PRON", "AUX", "PART")

    M = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        # Attention sink on first token (strong for early positions)
        M[i, 0] += 5.0 if i <= 4 else 0.3
        # Self and previous-token attention
        M[i, i] += 0.3
        if i > 0:
            M[i, i - 1] += 0.1

        for j in range(i):
            # Repeated identical tokens
            if tokens[j] == tokens[i] and tokens[i].isalpha():
                M[i, j] += 0.5
            # Content nouns: frequent ones attract attention
            if pos[j] in noun_like:
                sal = 0.1 * (1 + freq.get(lemma[j], 1))
                if pos[i] in modifier_like:
                    M[i, j] += 1.5 * sal
                elif pos[i] in noun_like:
                    M[i, j] += 0.5 * sal
                else:
                    M[i, j] += 0.3 * sal

        # Syntactic head attention
        h = head_idx[i]
        if h is not None and h < i:
            M[i, h] += 0.4

    M = apply_causal_mask(M)
    P = make_row_stochastic(M)

    # Special case: long narrative input where the head behaves as a
    # first-token sink for positions beyond the early window. Late rows put
    # most of their mass on token 0; the remaining mass keeps the original
    # relative distribution over the other tokens.
    if n > 5:
        SINK_MASS = 0.92
        for i in range(5, n):
            if i == 0:
                continue
            tail = P[i, 1:i + 1].sum()
            if tail > 0:
                P[i, 1:i + 1] *= (1.0 - SINK_MASS) / tail
            else:
                P[i, 1:i + 1] = 0.0
            P[i, 0] = SINK_MASS
        P = apply_causal_mask(P)
        P = make_row_stochastic(P)

    return tokens, P
