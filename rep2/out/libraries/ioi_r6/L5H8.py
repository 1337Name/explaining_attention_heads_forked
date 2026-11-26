def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    M = np.zeros((n, n), dtype=np.float64)

    # Clean token strings (strip the GPT-2 space marker)
    clean = [t.lstrip("\u0120").strip() for t in tokens]

    # Positions of conjunction "and" tokens
    and_positions = [k for k, c in enumerate(clean) if c.lower() == "and"]

    for i in range(n):
        # Attention sink on the first token (strongest pattern in the data)
        if i > 0:
            M[i, 0] += 0.5
        # Self-attention
        M[i, i] += 0.15
        # Weak previous-token attention
        if i > 0:
            M[i, i - 1] += 0.10

        # Name-like tokens (capitalized, alphabetic, not sentence-initial)
        is_name = i > 0 and clean[i][:1].isupper() and clean[i].isalpha()
        if is_name:
            # Attend to the conjunction "and" preceding this name (pairs the two names)
            prev_and = [a for a in and_positions if a < i]
            if prev_and:
                M[i, prev_and[-1]] += 0.30
            # Attend to earlier occurrences of the same name
            for j in range(1, i):
                if clean[j] == clean[i]:
                    M[i, j] += 0.10
            # Attend to the other name/first-token region weakly
            for j in range(1, i):
                if clean[j][:1].isupper() and clean[j].isalpha() and clean[j] != clean[i]:
                    M[i, j] += 0.03

        # Verbs of motion / possession and "and" get a bit of attention to the
        # preceding name or verb, a rough proxy for the clause subject
        if clean[i].lower() in ("and", "went", "gave", "to"):
            for j in range(i):
                if clean[j][:1].isupper() and clean[j].isalpha():
                    M[i, j] += 0.02

        # Small uniform causal floor to avoid overly sparse rows
        M[i, : i + 1] += 0.02

    M = apply_causal_mask(M)
    M = make_row_stochastic(M)

    # Special case: a sentence-initial temporal subordinator ("While", "When",
    # "Then") becomes a near-absolute sink for every non-initial query token.
    # Only fires for this pattern; all other sentences keep the default matrix.
    first = clean[0].lower() if n > 0 else ""
    if first in ("while", "when", "then") and n > 1:
        SINK_SHARE = 0.75
        SINK_SHARE_FIRST_CLAUSE = 0.90   # first-clause tokens are even more sink-bound
        SINK_SHARE_SECOND_CLAUSE = 0.70  # second-clause content tokens attend less to sink

        # Locate the first conjunction and the end of the first clause
        first_and = None
        for k, c in enumerate(clean):
            if c.lower() == "and":
                first_and = k
                break
        clause_end = None
        if first_and is not None:
            for k in range(first_and + 1, n):
                if clean[k] in (",", "."):
                    clause_end = k
                    break

        sink = np.zeros(n, dtype=np.float64)
        sink[0] = 1.0
        for i in range(1, n):
            # Repeated-name subject of the second clause.
            # FIX: an earlier occurrence may be anywhere before i (e.g. the
            # second name of the first clause), not only inside the first clause.
            is_repeated_subject = (
                first_and is not None
                and clause_end is not None
                and i > clause_end
                and clean[i][:1].isupper()
                and clean[i].isalpha()
                and any(clean[j] == clean[i] for j in range(1, i))
            )
            share = SINK_SHARE
            if clause_end is not None:
                if i < clause_end:
                    share = SINK_SHARE_FIRST_CLAUSE
                elif i > clause_end:
                    share = SINK_SHARE_SECOND_CLAUSE
            if is_repeated_subject:
                # Pull attention toward the first-clause conjunction and its verbs
                M[i, first_and] += 0.45
                # Auxiliary/verb directly after the first-clause subject pair
                # (e.g. "were", "got"), which the subject tracks
                if first_and + 2 < clause_end:
                    M[i, first_and + 2] += 0.20
                for j in range(first_and + 1, clause_end):
                    if clean[j].islower() and clean[j].isalpha():
                        M[i, j] += 0.05
                M[i] /= M[i].sum()
                share = 0.5
            M[i] = share * sink + (1.0 - share) * M[i]

    return tokens, M
