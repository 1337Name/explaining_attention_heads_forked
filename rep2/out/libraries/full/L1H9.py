def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    if n == 0:
        return tokens, np.zeros((0, 0))

    # Function-word-like tokens (determiners, auxiliaries, prepositions) get a small boost as keys.
    func_words = {"a", "the", "was", "were", "is", "to", "in", "of", "with",
                  "and", "her", "his", "she", "he", "it", "there", "so"}
    is_func = np.zeros(n)
    for j, t in enumerate(tokens):
        word = t.lstrip("\u0120").lower()
        if word in func_words:
            is_func[j] = 1.0

    M = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        row = np.full(i + 1, 0.02)
        # Attention sink on the first token, strongest for early queries and decaying with position.
        row[0] += 0.8 * np.exp(-i / 4.0) + 0.05
        # Self-attention.
        row[i] += 0.15
        # Mild preference for the immediately previous token.
        if i >= 1:
            row[i - 1] += 0.08
        # Small boost toward early function words (the 'a', 'was', 'there' pattern in early positions).
        js = np.arange(i + 1)
        row += 0.03 * is_func[: i + 1] * np.exp(-js / 10.0)

        # Special case: content-word queries (not function words, not punctuation/special tokens)
        # hardly attend to themselves, and keep a persistent attention sink on the first token.
        word_i = tokens[i].lstrip("\u0120").lower()
        is_content_query = (i >= 1 and word_i.isalpha() and word_i not in func_words)
        if is_content_query:
            row[i] = 0.02          # suppress self-attention for content words
            row[0] += 0.35         # persistent sink on the first token at all depths

        M[i, : i + 1] = row

    M = apply_causal_mask(M)
    return tokens, make_row_stochastic(M)
