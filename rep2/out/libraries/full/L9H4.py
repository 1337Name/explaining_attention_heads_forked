def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    if n == 0:
        return tokens, np.zeros((0, 0))

    doc = spacy_parse(sentence)
    fwd = align_tokens_to_spacy(sentence, tokens, tokenizer)

    # Map each model token to the model tokens covering its spaCy head.
    head_of = []
    for i in range(n):
        if fwd[i]:
            h = doc[fwd[i][0]].head.i
            head_of.append(h)
        else:
            head_of.append(None)

    S = np.full((n, n), 0.01, dtype=np.float64)

    for i in range(n):
        # Mild recency bias
        for j in range(i + 1):
            S[i, j] += 0.05 * np.exp(-(i - j) / 8.0)

        # Attention sink on the first token (strongest early in the sequence)
        S[i, 0] += 0.6 if i < 8 else 0.15

        # Self-attention, stronger on punctuation
        if tokens[i].strip("\u0120") in {".", ",", "!", "?", '!"'}:
            S[i, i] += 0.35
        else:
            S[i, i] += 0.15

        # Attend to the previous sentence-ending punctuation
        for j in range(i):
            if tokens[j] in {".", "!"}:
                S[i, j] += 0.05
        # Strongest weight on the most recent sentence end
        prev_ends = [j for j in range(i) if tokens[j] in {".", "!", '!"'}]
        if prev_ends:
            S[i, prev_ends[-1]] += 0.08

        # Repeated tokens / lexical relatives attend to earlier occurrences
        for j in range(i):
            if tokens[j] == tokens[i] and j != i:
                S[i, j] += 0.25
            elif j != i:
                sim = embedding_similarity(tokens, i, j, tokenizer)
                if sim > 0.5:
                    S[i, j] += 0.05 * sim

        # Syntactic: attend to the dependency head of the current word
        h = head_of[i]
        if h is not None:
            for j in range(i + 1):
                if h in fwd[j]:
                    S[i, j] += 0.35
                    break  # attend to the latest-but-first aligned head token

        # Determiners/pronouns/modifiers: boost head nouns and main verbs
        if fwd[i]:
            spacy_tok = doc[fwd[i][0]]
            if spacy_tok.pos_ in {"DET", "PRON", "ADJ", "ADV", "PRP$"}:
                for j in range(i):
                    if fwd[j] and doc[fwd[j][0]].pos_ in {"NOUN", "VERB", "PROPN"}:
                        S[i, j] += 0.08

    # Special case: the head is dominated by the first-token sink for
    # every non-initial position. Real attention on ordinary words is almost
    # entirely the sink, with little self/recency/lexical mass. Punctuation
    # keeps a slightly larger share of its own weights.
    punct = {".", ",", "!", "?", '!"'}
    for i in range(1, n):
        rest = S[i, :i + 1].copy()
        rest[0] = 0.0
        rest_sum = rest.sum()
        if rest_sum <= 0:
            continue
        f = 0.8 if tokens[i].strip("\u0120") in punct else 0.9
        new = np.zeros(n, dtype=np.float64)
        new[1:i + 1] = (1.0 - f) * rest[1:i + 1] / rest_sum
        new[0] = f
        S[i] = new

    S = apply_causal_mask(S)
    A = make_row_stochastic(S)
    return tokens, A
