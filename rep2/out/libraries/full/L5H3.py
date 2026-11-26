def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    if n == 0:
        return tokens, np.zeros((0, 0))

    doc = spacy_parse(sentence)
    tok_to_sp = align_tokens_to_spacy(sentence, tokens, tokenizer)
    sp_to_tok = align_spacy_to_tokens(sentence, tokens, tokenizer)

    # Model-token indices that cover each spaCy token's head (for syntax term)
    # and a per-model-token "verb-ness" flag for the verb-attraction term.
    verb_tok = [False] * n
    for ti, sids in enumerate(tok_to_sp):
        for si in sids:
            if si < len(doc) and doc[si].pos_ in ("VERB", "AUX"):
                verb_tok[ti] = True

    func_tok = [False] * n
    for ti, sids in enumerate(tok_to_sp):
        for si in sids:
            if si < len(doc) and doc[si].pos_ in (
                "PRON", "AUX", "ADP", "DET", "PART", "CCONJ", "SCONJ", "PUNCT"
            ):
                func_tok[ti] = True

    # Special-case handler: sentence-initial tokens (first token, or the token
    # right after a sentence-ending mark) are flagged so they can receive a
    # stronger attention-sink bias toward the first token.
    def _ends_sentence(tok):
        s = tok.replace("\u0120", "").strip()
        return len(s) > 0 and s[-1] in '.!?"'

    sent_start = [i == 0 or _ends_sentence(tokens[i - 1]) for i in range(n)]

    M = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        # Attention sink on first token
        M[i, 0] += 0.30
        # Special case: broader sink bias for tokens beyond the first two
        if i >= 2:
            M[i, 0] += 0.15
        # Special case: sentence-initial tokens lean harder on the first token
        if i > 0 and sent_start[i]:
            M[i, 0] += 0.25

        # Self attention
        M[i, i] += 0.10
        # Previous-token attention
        if i > 0:
            M[i, i - 1] += 0.20

        # Syntactic term: attend to model tokens covering the spaCy head
        for si in tok_to_sp[i]:
            if si >= len(doc):
                continue
            h = doc[si].head.i
            if h < len(sp_to_tok):
                head_toks = [j for j in sp_to_tok[h] if j <= i and j != i]
                if head_toks:
                    w = 0.40 / len(head_toks)
                    for j in head_toks:
                        M[i, j] += w

        # Function words / pronouns attend to nearest preceding verb
        # Special case: the verb-attraction weight is reduced from 0.20 to 0.05
        # because the real head rarely attends that strongly to nearby verbs.
        if func_tok[i]:
            verb_w = 0.05
            for j in range(i - 1, -1, -1):
                if verb_tok[j]:
                    M[i, j] += verb_w
                    break

        # Small uniform causal background
        M[i, : i + 1] += 0.02

    M = apply_causal_mask(M)
    M = make_row_stochastic(M)
    return tokens, M
