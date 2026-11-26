def predict_attention_map(sentence: str, tokenizer):
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    NEG = -1e9
    logits = np.full((n, n), NEG, dtype=np.float64)

    # Causal base: every token can see itself and all earlier tokens.
    for i in range(n):
        logits[i, : i + 1] = 0.0
        # Dominant sink on the first token.
        logits[i, 0] = 8.0
        # Mild self-attention.
        logits[i, i] = max(logits[i, i], 2.0)

    # Locate the first conjunction "and" (joins the two initial names).
    and_idx = None
    for j, t in enumerate(tokens):
        if t == "\u0120and":
            and_idx = j
            break

    # Repeated capitalized names (second mention) attend to the "and" token.
    # Special case: the "and" pull is weaker than before, so the sink keeps
    # more of the mass (matches observed sink share ~0.95).
    seen = set()
    for i, t in enumerate(tokens):
        clean = t.lstrip("\u0120")
        is_name = (t.startswith("\u0120") and clean[:1].isupper())
        if is_name and t in seen and and_idx is not None and and_idx < i:
            logits[i, and_idx] = max(logits[i, and_idx], 4.5)
        if is_name:
            seen.add(t)

    # Special case: a repeated common noun (second mention) attends to the
    # token that followed its first mention (induction-style), with a partial
    # pull that leaves most mass on the sink.
    try:
        doc = _get_nlp()(sentence)
        fwd = align_tokens_to_spacy(sentence, tokens, tokenizer)
        noun_tok = set()
        for ti, sids in enumerate(fwd):
            for si in sids:
                if si < len(doc) and doc[si].pos_ == "NOUN":
                    noun_tok.add(ti)
    except Exception:
        noun_tok = set()

    for i, t in enumerate(tokens):
        if i not in noun_tok:
            continue
        clean = t.lstrip("\u0120")
        if t.startswith("\u0120") and clean[:1].isupper():
            continue  # names handled above
        first = None
        for p in range(i):
            if tokens[p] == t and p in noun_tok:
                first = p
                break
        if first is not None and first + 1 < i:
            logits[i, first + 1] = max(logits[i, first + 1], 6.5)

    # Softmax over each causal row.
    attn = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        row = logits[i, : i + 1]
        row = row - row.max()
        e = np.exp(row)
        attn[i, : i + 1] = e / e.sum()

    attn = apply_causal_mask(attn)
    attn = make_row_stochastic(attn)
    return tokens, attn
