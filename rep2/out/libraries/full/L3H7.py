def predict_attention_map(sentence: str, tokenizer):
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    doc = spacy_parse(sentence)
    alignment = align_tokens_to_spacy(sentence, tokens, tokenizer)

    is_noun = np.zeros(n, dtype=bool)
    is_punct = np.zeros(n, dtype=bool)
    # NEW: function words / modifiers that tend to attend to the immediately preceding token
    is_func = np.zeros(n, dtype=bool)
    for i, sids in enumerate(alignment):
        for s in sids:
            if s < len(doc):
                if doc[s].pos_ in ("NOUN", "PROPN"):
                    is_noun[i] = True
                if doc[s].pos_ == "PUNCT":
                    is_punct[i] = True
                if doc[s].pos_ in ("DET", "CCONJ", "SCONJ", "ADP", "PART", "AUX", "ADJ"):
                    is_func[i] = True

    clean = [t.replace("\u0120", "").strip().lower() for t in tokens]

    M = np.zeros((n, n), dtype=np.float64)
    last_noun = None
    for i in range(n):
        # attention sink on the first token (dominant in the examples)
        M[i, 0] += 1.0
        # mild self-attention
        M[i, i] += 0.3
        # punctuation attends to the immediately preceding token
        if i > 0 and is_punct[i]:
            M[i, i - 1] += 1.0

        # NEW special case: function words / modifiers attend to the previous token
        # (e.g. "and"->"shrink", "the"->"cut", "to"->"it"), instead of the last noun.
        if i > 0 and is_func[i] and not is_punct[i]:
            M[i, i - 1] += 1.5
            M[i, 0] -= 0.5  # soften the sink for these rows
        # non-nouns attend to the most recent noun (subject/object head)
        elif last_noun is not None and not is_noun[i]:
            M[i, last_noun] += 1.5
        # nouns attend to earlier occurrences of the same word
        for j in range(i):
            if clean[j] and clean[j] == clean[i]:
                M[i, j] += 1.2
        if is_noun[i]:
            last_noun = i

    M = apply_causal_mask(M)
    return tokens, make_row_stochastic(M)
