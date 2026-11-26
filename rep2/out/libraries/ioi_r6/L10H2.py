def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    if n == 0:
        return tokens, np.zeros((0, 0))

    # Linguistic features via spaCy alignment
    doc = spacy_parse(sentence)
    aligned = align_tokens_to_spacy(sentence, tokens, tokenizer)
    is_propn = np.zeros(n, dtype=bool)
    is_conj_punct = np.zeros(n, dtype=bool)
    is_verb_like = np.zeros(n, dtype=bool)
    for ti, sids in enumerate(aligned):
        for si in sids:
            w = doc[si]
            if w.pos_ == "PROPN":
                is_propn[ti] = True
            if w.text in ("and", ",", "."):
                is_conj_punct[ti] = True
            if w.pos_ == "VERB":
                is_verb_like[ti] = True

    # Name-like tokens that are capitalized but not sentence-initial
    # also count as names (spaCy sometimes mislabels them).
    for ti, t in enumerate(tokens):
        clean = t.lstrip("\u0120")
        if ti > 0 and clean[:1].isupper() and clean.isalpha():
            is_propn[ti] = True

    # Index of first name mention (subject of first clause)
    name_idx = [j for j in range(n) if is_propn[j]]
    first_name = name_idx[0] if name_idx else None

    # Special-case gate: sentence opens with an intro/subordinating word
    # ("While", "When", "Then", ...) followed by a clause. In this pattern the
    # head routes most of its mass to the first token and mostly ignores
    # names and self-attention.
    intro_words = {"while", "when", "then", "after", "before", "as", "once", "if"}
    first_clean = tokens[0].lstrip("\u0120").lower()
    intro_pattern = (n >= 4 and first_clean in intro_words and not is_propn[0])

    logits = np.full((n, n), -np.inf)
    for i in range(n):
        for j in range(i + 1):
            s = 0.0
            if j == 0:
                s += 3.0  # first-token sink
            if j == i:
                s += 1.5  # self attention
            if j == i - 1:
                s += 0.5  # previous token
            if is_propn[j]:
                s += 2.0  # names attract attention, esp. from later tokens
                if i > 0 and is_verb_like[i] or (i > 0 and not is_propn[i] and i > 4):
                    s += 0.5
                if j == first_name:
                    s += 0.5
            if is_conj_punct[j]:
                s += 0.3

            # Targeted adjustment for the intro-word pattern only
            if intro_pattern and i > 0:
                if j == 0:
                    s += 5.0  # strong routing to the intro token
                elif is_propn[j]:
                    s -= 1.5  # name over-attraction is suppressed here

            logits[i, j] = s

    # Softmax per row over causal entries
    attn = np.zeros((n, n))
    for i in range(n):
        row = logits[i, : i + 1]
        row = row - row.max()
        e = np.exp(row)
        attn[i, : i + 1] = e / e.sum()

    attn = apply_causal_mask(attn)
    attn = make_row_stochastic(attn)
    return tokens, attn
