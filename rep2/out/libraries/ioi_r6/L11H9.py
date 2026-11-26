def predict_attention_map(sentence: str, tokenizer):
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    if n == 0:
        return tokens, np.zeros((0, 0))

    # Identify name-like / proper-noun model tokens via spaCy alignment
    doc = spacy_parse(sentence)
    align = align_tokens_to_spacy(sentence, tokens, tokenizer)
    is_name = np.zeros(n, dtype=bool)
    for ti, sids in enumerate(align):
        for si in sids:
            if si < len(doc) and (doc[si].pos_ == "PROPN" or doc[si].ent_type_ == "PERSON"):
                is_name[ti] = True

    # Special-case detector: two-name narrative pattern
    # (e.g. "When X and Y ..., Y gave ... to"). Fires only when >=2 name tokens
    # are present; otherwise the original weights are used unchanged.
    name_pair_pattern = int(is_name.sum()) >= 2
    sink_weight = 12.0 if name_pair_pattern else 3.0   # stronger first-token sink
    name_weight = 0.1 if name_pair_pattern else 1.0    # names no longer pull attention

    # Base scores
    scores = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(i + 1):
            if j == 0:
                s = sink_weight              # attention sink on first token
            elif j == i:
                s = 0.5                      # self-attention
            elif is_name[j]:
                s = name_weight              # names attract attention
            else:
                s = 0.1                      # weak diffuse baseline
            if j == i and is_name[j]:
                s += 0.3                     # names attend strongly to themselves
            if j == i - 1 and not is_name[j]:
                s += 0.05                    # slight previous-token bias
            scores[i, j] = s

    m = apply_causal_mask(scores)
    return tokens, make_row_stochastic(m)
