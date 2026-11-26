def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    if n == 0:
        return tokens, np.zeros((0, 0))

    # Map each model token to spaCy tokens, and each spaCy head to model tokens
    doc = spacy_parse(sentence)
    spacy_align = align_tokens_to_spacy(sentence, tokens, tokenizer)

    head_targets = []
    for i in range(n):
        targets = set()
        for k in spacy_align[i]:
            if k < len(doc):
                h = doc[k].head.i
                for t in range(n):
                    if h in spacy_align[t]:
                        targets.add(t)
        head_targets.append(targets)

    # Special-case detection: position of the first clause break (comma/period)
    clause_breaks = [k for k, t in enumerate(tokens) if t in (",", ".")]
    first_break = clause_breaks[0] if clause_breaks else None

    # Sentence-final period positions (used by the boundary handler)
    period_positions = [k for k, t in enumerate(tokens) if t == "."]

    # Per-token syntactic flags (used only by the second-clause handler)
    is_verb = [
        any(k < len(doc) and doc[k].pos_ == "VERB" for k in spacy_align[i])
        for i in range(n)
    ]
    is_name = [
        tokens[i].startswith("\u0120") and tokens[i][1:2].isupper()
        for i in range(n)
    ]

    M = np.full((n, n), 0.01, dtype=np.float64)
    for i in range(n):
        # Most recent clause break strictly before token i (used by refinement)
        prev_breaks = [b for b in clause_breaks if b < i]
        last_break = prev_breaks[-1] if prev_breaks else None

        for j in range(i + 1):
            s = 0.0
            # Previous-token bias (dominant positional pattern)
            if j == i - 1:
                s += 0.5
            # Attention sink on the first token
            if j == 0:
                s += 0.3
            # Self-attention, moderate
            if j == i:
                s += 0.15
            # Syntactic: attend to the dependency head of the word
            if j in head_targets[i] and j != i:
                s += 0.3
            # Names / conjunctions: attend back to conjunction or comma
            if tokens[i].startswith("\u0120") and tokens[i][1:2].isupper() and j < i:
                if tokens[j] in ("\u0120and", ","):
                    s += 0.15

            # Special case: after the first clause break
            if first_break is not None and i > first_break and j < i:
                if j == i - 1:
                    s += 0.4
                if j == 0 and j != i - 1:
                    s = max(s - 0.2, 0.0)
                if tokens[j] in (",", ".") and j != i:
                    s += 0.1

            # --- Targeted second-clause handler (fires only after first break) ---
            if first_break is not None and i > first_break:
                if j == 0 and j != i - 1:
                    s = 0.01
                if is_verb[i] and j == i - 1 and is_name[j]:
                    s = max(s - 0.3, 0.0)
                if is_verb[i] and tokens[j] in (",", ".") and j < i:
                    s += 0.35
                if j == i and tokens[i] in (",", "."):
                    s += 0.4
                if j == i and is_name[i]:
                    s += 0.25

            # --- Targeted first-clause handler (fires only up to first break) ---
            if first_break is not None and 2 <= i <= first_break and j <= i:
                if j == 0 and j != i - 1:
                    s = max(s - 0.25, 0.0)
                if j == i - 1 and j != 0:
                    s += 0.2
                if j == i and i == first_break and tokens[i] in (",", "."):
                    s += 0.3

            # --- Added clause-boundary handler ---
            if first_break is not None:
                if 2 <= i <= 5 and i <= first_break and j == 0 and j != i - 1:
                    s += 0.2
                if 2 <= i < first_break and j == i - 2 and j > 0:
                    s += 0.15
                if i == first_break:
                    if j == i - 2 and j > 0:
                        s += 0.25
                    if j == i - 1:
                        s = max(s - 0.2, 0.0)
                for p in period_positions:
                    if p < i and i - p <= 2 and j == p and p != first_break:
                        s += 0.2

            # --- Second-clause refinement (fires only after first break) ---
            if first_break is not None and i > first_break and j < i:
                # (R1) Verbs in the later clause attend only to the most recent
                # clause break, not to earlier commas/periods
                if (is_verb[i] and tokens[j] in (",", ".")
                        and last_break is not None and j != last_break):
                    s = max(s - 0.35, 0.0)
                # (R2) Two-back attention onto content words
                if j == i - 2 and j > 0 and tokens[j] not in (",", "."):
                    s += 0.2
                # (R3) Previous-token attention onto content words
                if j == i - 1 and tokens[j] not in (",", "."):
                    s += 0.2

            M[i, j] += s

    M = apply_causal_mask(M)
    M = make_row_stochastic(M)
    return tokens, M
