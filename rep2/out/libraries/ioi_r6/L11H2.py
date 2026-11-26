def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    if n == 0:
        return tokens, np.zeros((0, 0))

    # Identify person-name / proper-noun tokens via spaCy alignment
    doc = spacy_parse(sentence)
    fwd = align_tokens_to_spacy(sentence, tokens, tokenizer)
    name_mask = np.zeros(n, dtype=bool)
    for ti, sids in enumerate(fwd):
        if ti == 0:
            continue
        for s in sids:
            if s < len(doc) and (doc[s].ent_type_ == "PERSON" or doc[s].pos_ == "PROPN"):
                name_mask[ti] = True
                break
    names = [j for j in range(n) if name_mask[j]]

    # --- Special-case handler: sentence opens with a temporal subordinator
    # and introduces a pair of people.
    first = tokens[0].replace("\u0120", "").strip().lower()
    sink_mode = (first in {"when", "while", "then", "after", "before", "as", "once", "since"}
                 and len(names) >= 2)

    if sink_mode:
        first_name = names[0]
        second_name = names[1]  # second name of the first pair (the agent in the second clause)
        M = np.zeros((n, n), dtype=np.float64)
        for i in range(n):
            if i == 0:
                M[0, 0] = 1.0
                continue
            row = np.zeros(n, dtype=np.float64)
            row[0] += 0.85                      # dominant attention sink
            row[i] += 0.03                      # self-attention
            row[i - 1] += 0.02                  # previous token
            if not name_mask[i]:
                valid = [j for j in names if j <= i]
                for j in valid:
                    row[j] += 0.05 / len(valid)  # weak name attention
            is_verb = any(s < len(doc) and doc[s].pos_ == "VERB" for s in fwd[i])
            if is_verb and first_name <= i:
                row[first_name] += 0.10         # verb -> first name of first pair (original)
            if is_verb and second_name <= i:
                row[second_name] += 0.20        # NEW: verb -> second name of first pair (acting subject)

            # NEW: clause-boundary punctuation sheds part of the sink onto the introduced pair
            tok_clean = tokens[i].replace("\u0120", "").strip()
            if tok_clean in {",", "."}:
                shift = 0.25
                row[0] -= shift
                if first_name <= i:
                    row[first_name] += shift / 2
                if second_name <= i:
                    row[second_name] += shift / 2

            row[: i + 1] += 0.05 / (i + 1)      # diffuse causal baseline
            M[i] = row
        M = apply_causal_mask(M)
        M = make_row_stochastic(M)
        return tokens, M

    # --- Original behavior (unchanged) ---
    M = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        # Attention sink on the first token (dominant in all examples)
        if i > 0:
            M[i, 0] += 0.4
        # Self-attention
        M[i, i] += 0.1
        # Weak diffuse causal baseline
        M[i, : i + 1] += 0.1 / (i + 1)
        # Previous-token component
        if i > 0:
            M[i, i - 1] += 0.1
        # Non-name tokens attend to the person names mentioned earlier
        if names and not name_mask[i]:
            valid = [j for j in names if j <= i]
            if valid:
                for j in valid:
                    M[i, j] += 0.3 / len(valid)

    M = apply_causal_mask(M)
    M = make_row_stochastic(M)
    return tokens, M
