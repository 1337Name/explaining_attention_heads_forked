def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    if n == 0:
        return tokens, np.zeros((0, 0))

    def clean(t):
        return t.replace("\u0120", "").replace("\u010a", "").strip()

    def is_punct_end(t):
        c = clean(t)
        return c in {".", "!", "?", "!\"", "?\"", ".\"", "!'", "?'"} or c.endswith(('."', '!"', '?"'))

    def is_punct(t):
        c = clean(t)
        return len(c) > 0 and all(not ch.isalnum() for ch in c)

    def is_word(t):
        c = clean(t)
        return len(c) > 0 and all(ch.isalnum() for ch in c)

    # Function words that show strong self-attention in the real head
    STOP = {
        "the", "a", "an", "and", "or", "but", "to", "for", "of", "in", "on",
        "at", "by", "with", "from", "was", "were", "had", "has", "it", "its",
        "he", "she", "her", "his", "them", "they", "so", "very", "that",
        "this", "be", "is", "are", "as",
    }

    # Index of most recent sentence-ending punctuation before each position
    last_end = [-1] * n
    last = -1
    for i in range(n):
        last_end[i] = last
        if is_punct_end(tokens[i]):
            last = i

    M = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        row = np.zeros(n, dtype=np.float64)
        # Background: weak uniform over causal positions
        row[: i + 1] += 0.02

        # First-token sink
        row[0] += 0.6 if i > 0 else 1.0

        # Self-attention on punctuation / first token
        if is_punct(tokens[i]) or i == 0:
            row[i] += 0.9

        # Previous-token link (modifier/compound pattern)
        if i >= 1:
            row[i - 1] += 0.5
            # Stronger for adjective/noun-like continuations (non-punctuation, non-determiner)
            if not is_punct(tokens[i - 1]) and not is_punct(tokens[i]):
                row[i - 1] += 0.2

        # Sentence-initial tokens attend to the preceding sentence-ending punctuation
        if i >= 1 and is_punct_end(tokens[i - 1]):
            row[i - 1] += 2.5
        elif last_end[i] >= 0 and i - last_end[i] <= 3 and not is_punct(tokens[i]):
            row[last_end[i]] += 0.8

        # Tokens in the opening clause attend to the initial "Once"
        if i <= 6 and i > 0:
            row[0] += 0.3

        # --- Special case 1: word-internal subword continuation ---
        # e.g. "Mom"+"my", "blue"+"berries", "spark"+"ly", "spo"+"iling":
        # the continuation piece attends almost entirely to the preceding piece.
        if (i >= 1 and not tokens[i].startswith("\u0120")
                and is_word(tokens[i]) and is_word(tokens[i - 1])):
            row *= 0.1
            row[i - 1] += 3.0
        # --- Special case 2: function words ---
        # Function words attend strongly to themselves and largely skip the sink.
        elif i > 0 and clean(tokens[i]).lower() in STOP:
            row[i] += 1.0
            row[0] *= 0.3

        row[i + 1:] = 0.0
        M[i] = row

    M = apply_causal_mask(M)
    M = make_row_stochastic(M)
    return tokens, M
