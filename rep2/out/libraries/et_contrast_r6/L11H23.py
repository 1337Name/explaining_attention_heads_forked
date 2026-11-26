def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    if n == 0:
        return tokens, np.zeros((0, 0))

    doc = spacy_parse(sentence)
    align = align_tokens_to_spacy(sentence, tokens, tokenizer)

    FUNC_POS = {"AUX", "DET", "ADP", "PART", "PRON", "CCONJ", "SCONJ", "PUNCT", "SPACE", "X"}

    is_noun = np.zeros(n, dtype=bool)
    is_func = np.zeros(n, dtype=bool)
    is_punct = np.zeros(n, dtype=bool)
    norm = []
    for i, t in enumerate(tokens):
        s = t.replace("\u2581", "").lower()
        norm.append(s)
        pos_tags = [doc[k].pos_ for k in align[i] if k < len(doc)]
        if any(p in ("NOUN", "PROPN") for p in pos_tags):
            is_noun[i] = True
        is_func[i] = (len(pos_tags) == 0) or all(p in FUNC_POS for p in pos_tags) or s == ""
        is_punct[i] = (s == "") or all(p == "PUNCT" for p in pos_tags) if pos_tags else (s == "")

    # Baselines: the first token is a broad sink, not an absolute one.
    SINK = 3.5    # attention logit for the first token
    BASE = -1.0   # background logit for every other token
    PREV = 0.6    # local bias toward the immediately preceding token
    SELF = 0.2    # mild self-attention
    NOUN = 2.0    # pull toward the most recent noun (all query types)
    REP = 1.5     # pull toward an earlier identical content token
    DECAY = 0.9   # recency decay

    scores = np.full((n, n), -np.inf)
    last_noun = None
    for i in range(n):
        # Most recent noun strictly before i, excluding the sink position
        if i >= 1 and is_noun[i - 1] and i - 1 >= 1:
            last_noun = i - 1

        for j in range(0, i + 1):
            if j == 0:
                scores[i, j] = SINK
                continue
            s = BASE
            if j == i - 1:
                s += PREV
            if j == i:
                s += SELF
            # Recent-noun pull: weaker for punctuation queries
            if last_noun is not None and j == last_noun:
                w = 0.5 if is_punct[i] else 1.0
                s += w * NOUN * (DECAY ** (i - j))
            # Earlier identical content token: copy signal (any POS)
            if j < i and not is_func[i] and not is_func[j] and norm[j] == norm[i]:
                s += REP
            scores[i, j] = s

    attn = np.zeros((n, n))
    for i in range(n):
        row = scores[i, : i + 1]
        row = row - np.max(row)
        e = np.exp(row)
        attn[i, : i + 1] = e / e.sum()

    attn = apply_causal_mask(attn)
    attn = make_row_stochastic(attn)
    return tokens, attn
