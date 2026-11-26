def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    if n == 0:
        return tokens, np.zeros((0, 0))

    # Heuristic weights, loosely matched to the observed attention magnitudes
    W_PREV = 1.0      # strong attention to the previous token
    W_SELF = 0.25     # modest self-attention
    W_FIRST = 0.35    # attention sink on the first token
    W_REPEAT = 0.3    # attend to earlier identical/related token (copy-like)
    W_BOUNDARY = 0.4  # sentence-start tokens attend to most recent sentence boundary
    W_BG = 0.01       # small background over all causal positions

    # Added special-case parameters (fire only for the detected patterns)
    W_PUNCT_SELF = 0.5   # extra self-attention on punctuation tokens
    W_FUNC_PREV = 0.6    # extra previous-token attention after function words
    SINK_SCALE = 0.3     # damped first-token sink for content tokens

    FUNCTION_WORDS = {
        "the", "a", "an", "to", "was", "were", "is", "are", "of", "in", "on",
        "at", "for", "with", "from", "by", "and", "but", "so", "very", "much",
        "her", "his", "their", "its", "my", "your", "our", "he", "she", "it",
        "they", "that", "there",
    }

    def _clean(tok):
        return tok.replace("\u0120", "").replace("\u010a", "\n").strip()

    def _is_punct(tok):
        c = _clean(tok)
        return len(c) > 0 and not any(ch.isalnum() for ch in c)

    boundary_marks = {".", "!", "?", "\u010a"}
    M = np.zeros((n, n), dtype=np.float64)

    for i in range(n):
        is_punct_i = _is_punct(tokens[i])

        # Background uniform-causal mass
        M[i, : i + 1] += W_BG

        # Self attention
        M[i, i] += W_SELF
        # Special case: punctuation tokens strongly attend to themselves
        if is_punct_i:
            M[i, i] += W_PUNCT_SELF

        # First-token sink (damped for content tokens, full for punctuation)
        if i > 0:
            if is_punct_i:
                M[i, 0] += W_FIRST
            else:
                M[i, 0] += W_FIRST * SINK_SCALE

        # Previous-token attention
        if i >= 1:
            M[i, i - 1] += W_PREV
            # Special case: after a function word, attend more to the previous token
            if _clean(tokens[i - 1]).lower() in FUNCTION_WORDS:
                M[i, i - 1] += W_FUNC_PREV

        # Repetition / copy-like attention to earlier similar tokens
        if i >= 1:
            prev_matches = [j for j in range(i - 1)
                            if tokens[j] == tokens[i]]
            if prev_matches:
                share = W_REPEAT / len(prev_matches)
                for j in prev_matches:
                    M[i, j] += share
            else:
                # Mild semantic-similarity fallback via embeddings
                best_j, best_s = None, 0.5
                for j in range(i - 1):
                    s = embedding_similarity(tokens, i, j, tokenizer)
                    if s > best_s:
                        best_s, best_j = s, j
                if best_j is not None:
                    M[i, best_j] += W_REPEAT * 0.5

        # Sentence-start tokens: attend to most recent sentence boundary
        if i >= 2 and tokens[i - 1].strip() not in boundary_marks:
            for j in range(i - 1, -1, -1):
                if tokens[j].strip() in boundary_marks or tokens[j].endswith("."):
                    if j < i - 1:
                        M[i, j] += W_BOUNDARY * 0.5
                    break

    M = apply_causal_mask(M)
    M = make_row_stochastic(M)
    return tokens, M
