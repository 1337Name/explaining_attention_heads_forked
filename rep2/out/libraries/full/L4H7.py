def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    if n == 0:
        return tokens, np.zeros((0, 0))

    # Map model tokens to spaCy heads for a weak syntactic edge
    doc = spacy_parse(sentence)
    fwd = align_tokens_to_spacy(sentence, tokens, tokenizer)
    stop = {"the", "a", "an", "of", "to", "in", "on", "with", "and", "but",
            "was", "were", "is", "it", "he", "she", "they", "his", "her", "its"}

    def clean(t):
        return t.replace("\u0120", "").lower()

    S = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        # Sink on first token, strongest for early positions
        S[i, 0] += 0.6 if i < 4 else 0.25

        # Self-attention, larger for content words
        w = clean(tokens[i])
        is_content = w.isalpha() and w not in stop
        S[i, i] += 0.8 if is_content else 0.3

        # Previous-token bias
        if i > 0:
            S[i, i - 1] += 0.3

        # Repeated words attend to their earlier occurrence
        for j in range(i):
            if clean(tokens[j]) == w and w.isalpha():
                S[i, j] += 0.7
            elif w.isalpha() and embedding_similarity(tokens, i, j, tokenizer) > 0.6:
                S[i, j] += 0.15

        # Weak syntactic edge: attend to spaCy head if it is earlier
        if fwd[i]:
            head_idx = doc[fwd[i][0]].head.i
            heads_model = align_spacy_to_tokens(sentence, tokens, tokenizer)[head_idx]
            for hj in heads_model:
                if hj < i:
                    S[i, hj] += 0.3
                    break

    # --- Special-case handler (added on top of the original weights) ---
    # Pattern 1: the second token attends almost entirely to the first token
    # (e.g. "upon"->"Once", "there"->"Once"), with no self-attention.
    if n > 1:
        S[1, :] = 0.0
        S[1, 0] = 1.0

    for i in range(2, n):
        w = clean(tokens[i])
        # Pattern 2: function words and punctuation keep substantial self-attention
        if not (w.isalpha() and w not in stop):
            S[i, i] += 0.6
        # Pattern 3: repeated words do not strongly copy their earlier occurrence
        if w.isalpha():
            for j in range(i):
                if clean(tokens[j]) == w:
                    S[i, j] = max(S[i, j] - 0.63, 0.0)

    S = apply_causal_mask(S)
    return tokens, make_row_stochastic(S)
