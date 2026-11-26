def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    if n == 0:
        return tokens, np.zeros((0, 0))

    clean = [t.lstrip("\u0120").lstrip("##").lower() for t in tokens]
    boundary = {".", "!", "?", "\u010a", "\n", "?\"", ".\"", "!\""}
    conj = {"and", "but", "or", "because"}

    # --- Added: function-word / punctuation inventory for the special-case path ---
    func_words = {
        "a", "an", "the", "to", "in", "on", "at", "with", "upon", "of", "for",
        "by", "from", "and", "but", "or", "because", "so", "then", "until",
        "was", "had", "he", "she", "they", "his", "her", "its", "it", "that",
    }
    punct = {",", ";", ":", "'", "\"", "'s", "s"} | boundary

    def is_func(w):
        return w in func_words or w in conj or w in punct or w == ""

    def is_content(w):
        return (w != "" and not is_func(w) and any(ch.isalpha() for ch in w))

    # Nearest preceding function/punctuation token for each position (-1 if none)
    nearest_func = [-1] * n
    last = -1
    for i in range(n):
        nearest_func[i] = last
        if is_func(clean[i]):
            last = i

    logits = np.full((n, n), -1e9, dtype=np.float64)

    for i in range(n):
        content_i = is_content(clean[i])
        func_i = is_func(clean[i])
        # Base scores for each allowed key j <= i
        for j in range(i + 1):
            s = 0.0
            # Sink on the first token (dominant in examples)
            if j == 0:
                s += 2.0
            # Strong previous-token bias
            if j == i - 1:
                s += 2.0
            # Self attention, weaker
            if j == i:
                s += 0.8
            # Attend to clause/sentence boundaries and conjunctions
            if j < i and (clean[j] in boundary or clean[j] in conj):
                s += 0.7
            # Repeated word (e.g. 'cat' -> 'cat', 'Mighty' -> 'Mighty')
            if j < i and clean[j] == clean[i] and clean[i] != "":
                s += 1.0
            # Small semantic/morphological relatedness
            if j < i:
                try:
                    sim = embedding_similarity(tokens, i, j, tokenizer)
                    s += 0.5 * max(0.0, sim)
                except Exception:
                    pass

            # --- Added special-case handler (only fires for the detected pattern) ---
            # Content words: previous-token bias is weak between content words,
            # and they instead route to the nearest preceding function word/punct.
            if content_i:
                if j == i - 1 and is_content(clean[j]):
                    s -= 1.0
                if j == nearest_func[i] and j >= 0:
                    s += 1.5
            # Punctuation / function words: stronger self-attention.
            if (func_i or clean[i] in boundary) and j == i:
                s += 1.0

            logits[i, j] = s

    # Causal softmax with a sharpening temperature
    temp = 0.7
    m = np.full((n, n), 0.0, dtype=np.float64)
    for i in range(n):
        row = logits[i, : i + 1] / temp
        row = row - row.max()
        e = np.exp(row)
        m[i, : i + 1] = e / e.sum()

    m = apply_causal_mask(m)
    m = make_row_stochastic(m)
    return tokens, m
