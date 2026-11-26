def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    M = np.zeros((n, n), dtype=np.float64)

    def _is_word(tok):
        # Alphabetic word-piece or word-initial token (ignoring the leading space marker)
        s = tok[1:] if tok.startswith("\u0120") else tok
        return len(s) > 0 and s[0].isalpha()

    for i, t in enumerate(tokens):
        # Attention-sink component: most heads' mass goes to the first token.
        # Special case: in longer contexts this head stops sinking into token 0
        # for most positions, so the sink weight is reduced past the first few tokens.
        sink = 0.45
        if i >= 4:
            sink = 0.05
        M[i, 0] += sink

        # Previous-token component; stronger for word-piece continuations
        # (tokens without a leading space that are alphabetic, e.g. "oll", "cy").
        if i > 0:
            is_continuation = (not t.startswith("\u0120")) and len(t) > 0 and t[0].isalpha()
            prev_weight = 0.6 if is_continuation else 0.3
            # Special case: word-initial tokens following another word strongly
            # attend to the immediately preceding word.
            if t.startswith("\u0120") and _is_word(tokens[i - 1]) and _is_word(t):
                prev_weight = 0.6
            M[i, i - 1] += prev_weight

        # Self-attention component.
        M[i, i] += 0.1
        # Diffuse background over the causal prefix.
        M[i, : i + 1] += 0.15 / (i + 1)

    M = apply_causal_mask(M)
    M = make_row_stochastic(M)
    return tokens, M
