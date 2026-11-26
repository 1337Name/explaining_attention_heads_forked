def predict_attention_map(sentence: str, tokenizer):
    from collections import Counter
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    if n == 0:
        return tokens, np.zeros((0, 0))

    doc = spacy_parse(sentence)
    align = align_tokens_to_spacy(sentence, tokens, tokenizer)

    # Topic nouns: lemmas of nouns repeated in the text (fallback: most common noun)
    counts = Counter(w.lemma_.lower() for w in doc if w.pos_ in ("NOUN", "PROPN"))
    topic = {l for l, c in counts.items() if c >= 2}
    if not topic and counts:
        topic = {counts.most_common(1)[0][0]}

    topic_idx = []
    is_topic = [False] * n
    for ti, sids in enumerate(align[:n]):
        for si in sids:
            w = doc[si]
            if w.pos_ in ("NOUN", "PROPN") and w.lemma_.lower() in topic:
                topic_idx.append(ti)
                is_topic[ti] = True
                break

    # Query types that tend to point at the topic noun
    attend_types = {"DET", "PRON", "ADJ", "VERB", "ADP", "AUX", "PART"}
    query_type = ["OTHER"] * n
    for ti, sids in enumerate(align[:n]):
        if sids:
            query_type[ti] = doc[sids[0]].pos_

    M = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        # Attention sink on the first token
        M[i, 0] += 0.3
        # Self and previous-token baseline
        M[i, i] += 0.1
        if i > 0:
            M[i, i - 1] += 0.05

        prev_topic = [j for j in topic_idx if j <= i and j != i]
        if prev_topic:
            if is_topic[i]:
                # Topic nouns attend to earlier mentions of the topic
                w_topic = 0.35
            elif query_type[i] in attend_types:
                w_topic = 0.25
            else:
                w_topic = 0.05
            for j in prev_topic:
                M[i, j] += w_topic / len(prev_topic)

    # Special case: texts with a repeated topic noun. The real head is a
    # strong first-token sink here and copies earlier topic mentions only
    # weakly, so shift most of each non-initial row onto token 0 while
    # keeping the original relative weights of the remaining entries.
    if topic_idx:
        for i in range(1, n):
            row = M[i].copy()
            row[0] = 0.0
            rest_sum = row.sum()
            if rest_sum > 0:
                row = row / rest_sum
            sink = 0.9 if is_topic[i] else 0.85
            new_row = np.zeros(n, dtype=np.float64)
            new_row[0] = sink
            new_row[1:i + 1] = (1.0 - sink) * row[1:i + 1]
            if rest_sum <= 0:
                new_row[0] = 1.0
            M[i] = new_row

    M = apply_causal_mask(M)
    M = make_row_stochastic(M)
    return tokens, M
