def predict_attention_map(sentence: str, tokenizer):
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    if n == 0:
        return tokens, np.zeros((0, 0))

    doc = spacy_parse(sentence)
    align = align_tokens_to_spacy(sentence, tokens, tokenizer)

    # Per model token: is it a noun, and is it a referring word (det/pronoun)?
    is_noun = np.zeros(n, dtype=bool)
    is_ref = np.zeros(n, dtype=bool)
    ref_words = {"the", "he", "she", "her", "his", "it", "they", "them",
                 "its", "their", "him", "a"}
    for i, sids in enumerate(align):
        pos_tag = doc[sids[0]].pos_ if sids else ""
        word = tokens[i].lstrip("\u0120").lower()
        if pos_tag in ("NOUN", "PROPN"):
            is_noun[i] = True
        if pos_tag in ("DET", "PRON") or word in ref_words:
            is_ref[i] = True

    M = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        # Attention sink on the first token
        M[i, 0] += 0.30
        # Self and previous-token components
        M[i, i] += 0.15
        if i > 0:
            M[i, i - 1] += 0.10

        # Referential pattern: attend to recent nouns (likely antecedents)
        prev_nouns = [j for j in range(i) if is_noun[j]]
        if prev_nouns:
            if is_ref[i]:
                M[i, prev_nouns[-1]] += 0.40
                if len(prev_nouns) > 1:
                    M[i, prev_nouns[-2]] += 0.10
            else:
                M[i, prev_nouns[-1]] += 0.05

        # Mild diffuse attention to earlier content nouns
        for j in prev_nouns[-3:]:
            M[i, j] += 0.02

    # Special case: this head mostly sinks to the first token. Most rows
    # put ~0.9 of their mass on token 0, and noun-directed attention is
    # only real for referring words (det/pronoun). Adjust only these rows.
    for i in range(1, n):
        prev_nouns = [j for j in range(i) if is_noun[j]]
        if is_ref[i]:
            noun_scale = 0.5
            sink_bonus = 0.6
        else:
            noun_scale = 0.1
            sink_bonus = 1.0
        for j in prev_nouns:
            M[i, j] *= noun_scale
        M[i, 0] += sink_bonus

    M = apply_causal_mask(M)
    return tokens, make_row_stochastic(M)
