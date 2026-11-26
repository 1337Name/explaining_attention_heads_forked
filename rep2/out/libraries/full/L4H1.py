def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    if n == 0:
        return tokens, np.zeros((0, 0))

    def norm(t):
        return t.replace("\u0120", "").replace("\u010a", "").strip().lower()

    punct = {".", "!", "?", ",", '"', "!\""}
    clean = [norm(t) for t in tokens]
    is_punct = [clean[j] in punct or tokens[j].strip() in punct for j in range(n)]

    # --- New: sentence-end detection and function-word list (special-case inputs) ---
    sent_end = {".", "!", "?"}
    end_flag = [clean[j] in sent_end or tokens[j].strip() in sent_end for j in range(n)]
    first_end = next((j for j in range(n) if end_flag[j]), n)
    function_words = {"a", "an", "the", "was", "had", "and", "to", "in", "of", "is",
                      "it", "he", "she", "his", "her", "with", "for", "on", "at"}

    M = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(i + 1):
            val = 0.1
            # Strong attention sink on the first token ("Once")
            if j == 0:
                val += 2.0
            # Self attention
            if j == i:
                val += 1.0
            # Previous-token attention
            if j == i - 1:
                val += 0.6
            # Repeated / same-lemma tokens attend to each other
            # (New: function-word repeats are excluded; they are not coreferential)
            if j < i and clean[j] == clean[i] and clean[i] != "" \
                    and clean[j] not in function_words:
                val += 1.5
            # Sentence-boundary punctuation acts as a secondary sink
            if is_punct[j] and j > 0:
                val += 0.5
            # Mild recency bias
            val += 0.3 * np.exp(-(i - j) / 10.0)
            # New: after the first sentence ends, later tokens route heavily to the
            # first-token sink (the real head's "Once" attention rises in later sentences)
            if i > first_end and j == 0:
                val += 1.5
            M[i, j] = val

    M = apply_causal_mask(M)
    M = make_row_stochastic(M)
    return tokens, M
