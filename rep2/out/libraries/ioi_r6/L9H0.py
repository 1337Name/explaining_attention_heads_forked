def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    if n == 0:
        return tokens, np.zeros((0, 0))

    # Clean word forms and identify name-like tokens (capitalized, not first token)
    words = [t.lstrip("\u0120").strip() for t in tokens]
    is_name = [(i > 0 and len(w) > 0 and w[0].isupper() and w.isalpha())
               for i, w in enumerate(words)]

    # Distinct names in order of first appearance
    names_in_order = []
    for i, w in enumerate(words):
        if is_name[i] and w not in names_in_order:
            names_in_order.append(w)

    # Most recent name occurrence before position i
    def last_name_before(i):
        for j in range(i - 1, -1, -1):
            if is_name[j]:
                return words[j]
        return None

    # Time-like / clause-final content tokens that route to the sink (first token)
    sink_words = {"went", "working", "commuting", "house", "school", "hospital",
                  "restaurant", "to", "gave", "give", "drink", "snack"}

    S = np.zeros((n, n), dtype=np.float64)

    for i in range(n):
        w = words[i]
        # Attention-sink-like behaviour onto first token
        S[i, 0] += 0.8 if w.lower() in sink_words else 0.4

        # Self attention
        S[i, i] += 0.5

        # Previous token
        if i - 1 >= 0:
            S[i, i - 1] += 0.3

        if is_name[i]:
            # Name attends to earlier mentions of the same name (first occurrence favored)
            for j in range(i):
                if is_name[j] and words[j] == w:
                    S[i, j] += 1.0 if j == min(k for k in range(n)
                                               if is_name[k] and words[k] == w) else 0.6
                elif is_name[j]:
                    S[i, j] += 0.3
        else:
            # Non-name tokens attend to names, favoring the first-mentioned name
            for j in range(i):
                if is_name[j]:
                    S[i, j] += 0.25 if words[j] == names_in_order[0] else 0.15

        # Final-region token (e.g. the trailing "to") attends to the non-repeated name
        if i >= n - 3 and len(names_in_order) >= 2:
            last = last_name_before(i)
            other = [nm for nm in names_in_order if nm != last]
            if other:
                for j in range(i):
                    if is_name[j] and words[j] == other[0]:
                        S[i, j] += 1.2

    # Special case: sentence opens with a temporal clause subordinator
    clause_openers = {"while", "when", "then", "after", "before", "as", "once"}
    if n > 1 and words[0].lower() in clause_openers:
        final_start = n - 3
        for i in range(1, n):
            # Original muting of name-to-name attention
            for j in range(1, i):
                if is_name[j]:
                    S[i, j] *= 0.3
            S[i, 0] += 1.0

            if i < final_start:
                # Sink should dominate (~0.85 share); self/prev/name attention is suppressed.
                S[i, 1:i + 1] *= 0.25
                rest = S[i, 1:i + 1].sum()
                S[i, 0] += 7.0 * rest
            else:
                if i == n - 1:
                    # Trailing "to": keep a substantial sink share and only a
                    # moderate re-boost of the non-repeated name.
                    last = last_name_before(i)
                    other = [nm for nm in names_in_order if nm != last]
                    if other:
                        for j in range(1, i):
                            if is_name[j] and words[j] == other[0]:
                                S[i, j] += 0.6
                else:
                    # Object-noun / determiner positions in the final region
                    # (e.g. "a snack", "a ring") route mainly to the sink, not
                    # to the non-repeated name.
                    S[i, 1:i + 1] *= 0.25
                    rest = S[i, 1:i + 1].sum()
                    S[i, 0] += 7.0 * rest

                # "the" in "give the X to" re-attends to the earlier object noun
                # introduced after "a" (e.g. "got a ring ... the ring").
                if words[i].lower() == "the":
                    for k in range(2, i):
                        if (words[k - 1].lower() == "a" and not is_name[k]
                                and words[k].isalpha()):
                            S[i, k] += 1.0

    # Small uniform floor so no row is degenerate
    S += 0.01
    S = apply_causal_mask(S)
    attn = make_row_stochastic(S)
    return tokens, attn
