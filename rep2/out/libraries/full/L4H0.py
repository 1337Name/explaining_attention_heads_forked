def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    if n == 0:
        return tokens, np.zeros((0, 0))

    doc = spacy_parse(sentence)
    fwd = align_tokens_to_spacy(sentence, tokens, tokenizer)   # model tok -> spacy toks
    back = align_spacy_to_tokens(sentence, tokens, tokenizer)  # spacy tok -> model toks

    dep_heads = {"det", "dobj", "obj", "pobj", "poss", "amod", "nsubj",
                 "nsubjpass", "prep", "aux", "advmod", "neg", "compound",
                 "attr", "dative", "npadvmod"}
    strong_pos = {"DET", "PRON", "ADJ", "NOUN", "PROPN", "ADP", "AUX", "PART"}
    # Special-case patterns (new): content words tend to dump mass on the
    # sink token; determiners tend to look at the immediately preceding token.
    sink_pos = {"VERB", "NOUN", "PROPN", "PRON", "ADJ", "ADV"}

    M = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        # Positional components: attention sink, self, previous token
        M[i, 0] += 0.25
        M[i, i] += 0.15
        if i > 0:
            M[i, i - 1] += 0.10

        # Syntactic component: attend to the governing word of this token
        sids = fwd[i] if i < len(fwd) else []
        if sids:
            w = doc[sids[0]]
            if w.head.i != w.i:
                cands = [j for j in back[w.head.i] if j < i]
                if cands:
                    j = cands[0]
                    if w.dep_ in dep_heads or w.pos_ in strong_pos:
                        weight = 0.45
                    else:
                        weight = 0.20
                    M[i, j] += weight
            if w.pos_ == "VERB":
                M[i, i] += 0.10

            # Special case: content words in the body of the text route
            # much of their attention to the sink token (position 0).
            if i >= 4 and w.pos_ in sink_pos:
                M[i, 0] += 0.50
            # Special case: determiners/function words attend to the
            # immediately preceding token.
            if w.pos_ == "DET" and i > 0:
                M[i, i - 1] += 0.40

        # Small diffuse component over the causal prefix
        M[i, : i + 1] += 0.02

    M = apply_causal_mask(M)
    M = make_row_stochastic(M)
    return tokens, M
