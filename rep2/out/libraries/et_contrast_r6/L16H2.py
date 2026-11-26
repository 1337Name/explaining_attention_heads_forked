def predict_attention_map(sentence: str, tokenizer):
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    if n == 0:
        return tokens, np.zeros((0, 0))

    # spaCy POS per model token (first overlapping spaCy token)
    doc = spacy_parse(sentence)
    al = align_tokens_to_spacy(sentence, tokens, tokenizer)
    pos = []
    for i in range(n):
        sids = al[i]
        pos.append(doc[sids[0]].pos_ if sids else "X")

    CONTENT = {"NOUN", "PROPN"}
    SELF_W = 0.03
    M = np.zeros((n, n), dtype=np.float64)
    M[0, 0] = 1.0

    for i in range(1, n):
        cur, prv = pos[i], pos[i - 1]

        # Weight on the immediately preceding token, chosen by the
        # syntactic relation implied by the (previous, current) POS pair.
        # Default: almost all mass goes to the first token (attention sink).
        p = 0.05
        if cur in CONTENT and prv == "ADP":
            # object of a preposition: attends to the preposition
            p = 0.45
        elif cur == "DET" and prv in {"VERB", "AUX"}:
            # object determiner right after a verb
            p = 0.60
        elif cur == "DET" and prv == "PUNCT":
            # determiner opening a new clause after punctuation
            p = 0.20
        elif cur in CONTENT and prv == "DET":
            # noun completing a determiner phrase
            p = 0.20
        elif cur in CONTENT and prv in CONTENT:
            # multi-token names / compounds
            p = 0.15
        elif cur in {"AUX", "VERB"} and prv in CONTENT:
            # verb/auxiliary after a noun phrase: weak look-back
            p = 0.12
        elif cur == "ADP" and prv == "AUX":
            # preposition after auxiliary: weak look-back
            p = 0.12

        M[i, i - 1] += p
        M[i, 0] += max(1.0 - p - SELF_W, 0.0)
        M[i, i] += SELF_W

    M = apply_causal_mask(M)
    M = make_row_stochastic(M)
    return tokens, M
