def predict_attention_map(sentence: str, tokenizer):
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    M = np.zeros((n, n), dtype=np.float64)

    def norm_tok(t):
        return t.replace("\u0120", "").replace("\u010a", "").strip().lower()

    norm = [norm_tok(t) for t in tokens]
    punct = {".", ",", "!", "?"}
    is_punct = [t in punct for t in norm]
    stop = {"the", "a", "an", "and", "of", "to", "in", "on", "was", "he", "she",
            "it", "they", "his", "her", "i", "is", "were", "had", "with", "at", "for"}

    # Special-case regime: in longer passages the head behaves as a strong
    # first-token sink, and repeated content words do not attend back to
    # their earlier occurrence. Short inputs keep the original behavior.
    sink_regime = n > 8

    for i in range(n):
        row = np.zeros(n)

        # Sink / first-token attention: strong for the opening tokens of the text
        if i < 4:
            row[0] += 0.9
        else:
            row[0] += 0.7 if sink_regime else 0.05

        # Self-attention baseline
        row[i] += 0.15

        # Previous-token attention (common for function words and fragments)
        if i > 0:
            row[i - 1] += 0.2

        # Repeated content words attend to their earlier occurrence
        if norm[i] and norm[i] not in stop and not is_punct[i]:
            prev = [j for j in range(i) if norm[j] == norm[i]]
            if prev:
                if not sink_regime:
                    row[prev[-1]] += 0.8
            else:
                row[i] += 0.3

        # Attention to recent sentence-ending / clause punctuation
        if i > 0:
            back = [j for j in range(i) if norm[j] == "."]
            if back and not is_punct[i]:
                row[back[-1]] += 0.1

        # Function words lean toward the preceding content word
        if norm[i] in stop and i > 0:
            for j in range(i - 1, max(-1, i - 4), -1):
                if not is_punct[j] and norm[j] not in stop:
                    row[j] += 0.15
                    break

        M[i] = row

    M = apply_causal_mask(M)
    M = make_row_stochastic(M)
    return tokens, M
