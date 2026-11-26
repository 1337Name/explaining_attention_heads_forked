def predict_attention_map(sentence: str, tokenizer):
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    M = np.zeros((n, n), dtype=np.float64)
    if n == 0:
        return tokens, M

    # Linguistic features via spaCy alignment
    try:
        doc = spacy_parse(sentence)
        fwd = align_tokens_to_spacy(sentence, tokens, tokenizer)
        pos = []
        for sids in fwd:
            pos.append(doc[sids[0]].pos_ if sids else "X")
    except Exception:
        pos = ["X"] * n

    norm = [t.replace("\u0120", "").lower() for t in tokens]
    noun_like = {"NOUN", "PROPN"}
    pron_like = {"PRON"}

    for i in range(n):
        # Attention-sink behaviour toward the first token(s)
        M[i, 0] += 1.0
        if n > 1 and i >= 1:
            M[i, 1] += 0.3

        # Self and previous-token attention
        M[i, i] += 0.5
        if i >= 1:
            M[i, i - 1] += 0.2

        # Repeated tokens / same word earlier in the text
        for j in range(i):
            if norm[j] and norm[j] == norm[i]:
                M[i, j] += 0.5
            else:
                sim = embedding_similarity(tokens, i, j, tokenizer)
                if sim > 0.6:
                    M[i, j] += 0.15 * sim

        # Pronouns / determiners attend to the most recent noun (coreference-like)
        if pos[i] in pron_like or norm[i] in {"he", "she", "they", "it", "her", "his", "their"}:
            for j in range(i - 1, -1, -1):
                if pos[j] in noun_like:
                    M[i, j] += 0.8
                    break

        # Nouns and verbs weakly attend to the most recent noun/verb
        if pos[i] in noun_like or pos[i] in {"VERB", "AUX"}:
            for j in range(i - 1, -1, -1):
                if pos[j] in noun_like:
                    M[i, j] += 0.2
                    break

    M = apply_causal_mask(M)
    M = make_row_stochastic(M)
    return tokens, M
