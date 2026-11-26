def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    from collections import Counter

    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    if n == 0:
        return tokens, np.zeros((0, 0), dtype=np.float64)

    # Linguistic features per model token (via spaCy alignment)
    doc = spacy_parse(sentence)
    align = align_tokens_to_spacy(sentence, tokens, tokenizer)
    pos = []
    for sids in align:
        pos.append(doc[sids[0]].pos_ if sids else "X")

    noun_like = {"NOUN", "PROPN"}
    # Function/modifier-like tokens that tend to point at the nearest noun
    dependent_like = {"DET", "ADJ", "PRON", "ADP", "VERB", "AUX", "NUM", "ADV"}

    norm_tok = [t.lstrip("\u0120").lower() for t in tokens]
    noun_idx = [j for j in range(n) if pos[j] in noun_like]
    noun_counts = Counter(norm_tok[j] for j in noun_idx)

    W = np.zeros((n, n), dtype=np.float64)

    for i in range(n):
        # Strong attention-sink behaviour on the first token
        W[i, 0] += 0.5
        # Self and previous-token components
        W[i, i] += 0.15
        if i > 0:
            W[i, i - 1] += 0.05

        prev_nouns = [j for j in noun_idx if j <= i]

        # Function words / modifiers / verbs attend to the nearest preceding noun
        if pos[i] in dependent_like and prev_nouns:
            W[i, prev_nouns[-1]] += 0.5

        # Nouns attend to earlier mentions of the most salient (repeated) entity
        if pos[i] in noun_like:
            earlier = [j for j in prev_nouns if j < i]
            if earlier:
                best = max(earlier, key=lambda j: (noun_counts[norm_tok[j]], j))
                W[i, best] += 0.3
                # Also point at the nearest earlier noun for local context
                W[i, earlier[-1]] += 0.15

        # --- Special-case handler (fires only for the patterns below) ---
        if i > 0 and pos[i] == "PUNCT":
            # Punctuation attends only weakly to the sink; keep the rest as-is
            W[i, 0] *= 0.1
        elif i > 0:
            # Content tokens: attention is almost entirely on the first token;
            # the local/noun-directed weights are heavily damped.
            off = W[i].copy()
            off[0] = 0.0
            W[i] = off * 0.1
            W[i, 0] += 0.5

    W = apply_causal_mask(W)
    W = make_row_stochastic(W)
    return tokens, W
