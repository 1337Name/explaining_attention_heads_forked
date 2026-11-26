def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    doc = spacy_parse(sentence)
    fwd = align_tokens_to_spacy(sentence, tokens, tokenizer)

    # Identify proper-noun (name) token positions and commas
    is_name = np.zeros(n, dtype=bool)
    for i, sids in enumerate(fwd):
        if any(doc[k].pos_ == "PROPN" for k in sids if k < len(doc)):
            is_name[i] = True
    comma_idx = [i for i, t in enumerate(tokens) if t.strip() in (",", "Ġ,")]
    first_comma = comma_idx[0] if comma_idx else None

    # clause boundary. Prefer a sentence-internal period; otherwise the
    # first comma (or, for a sentence-initial adverbial like "Then,", the
    # first auxiliary verb after it, so we skip the first clause's names).
    period_idx = [i for i, t in enumerate(tokens) if t.strip() in (".", "Ġ.")]
    boundary = None
    if period_idx:
        boundary = period_idx[0]
    elif first_comma is not None:
        boundary = first_comma
        if first_comma <= 2:
            for j in range(first_comma + 1, n):
                if tokens[j] in ("Ġwere", "Ġwas", "Ġare", "Ġis"):
                    boundary = j
                    break

    # Second-clause subject: first name after the boundary
    s2 = None
    if boundary is not None:
        for j in range(boundary + 1, n):
            if is_name[j]:
                s2 = j
                break
    if s2 is None and first_comma is not None:
        for j in range(first_comma + 1, n):
            if is_name[j]:
                s2 = j
                break
    if s2 is None:
        # fallback: last name token in the sentence
        names = np.where(is_name)[0]
        s2 = int(names[-1]) if len(names) else None

    # special-case handler for sentence-initial subordinators
    # ("While ...," / "When ..."). Fires only for this pattern.
    special = (
        n > 0
        and tokens[0].strip() in ("While", "When", "ĠWhile", "ĠWhen")
        and first_comma is not None
    )
    # special-case handler for sentence-initial "Then,". Fires only
    # for this pattern; the sentence-initial token acts as a stronger sink,
    # the second-clause subject is looked up more weakly, and "and" pulls
    # on first-clause names.
    then_case = (
        n > 0
        and tokens[0].strip() in ("Then", "ĠThen")
        and first_comma is not None
        and not special
    )
    sink_w = 0.6 if special else 0.3          # sink share for all tokens
    self_w = 0.10 if special else 0.15        # self-attention weight
    post_bonus = 0.40 if special else 0.25    # extra sink pull after boundary
    trigger_w = 0.5 if special else 1.0       # look-up strength to subject
    if then_case:
        sink_w = 0.6
        self_w = 0.10
        post_bonus = 0.40
        trigger_w = 0.3

    # Verbs / "to" tokens that should look up the subject
    trigger = {"Ġto", "Ġgave", "Ġgive", "Ġdecided", "Ġgive"}

    M = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        row = np.zeros(n)
        # attention sink on first token
        row[0] += sink_w
        # self and previous-token attention
        row[i] += self_w
        if i > 0:
            row[i - 1] += 0.05
        # tokens past the clause boundary lean harder on the sink
        if boundary is not None and i > boundary:
            row[0] += post_bonus
        # names attend to sentence-initial token and to earlier names
        if is_name[i]:
            row[0] += 0.5
            for j in np.where(is_name[: i])[0]:
                row[j] += 0.15
        # tokens after the first comma attend to first-clause names
        if first_comma is not None and i > first_comma:
            for j in np.where(is_name[:first_comma])[0]:
                row[j] += 0.1
        # NEW: in "Then, X and Y ..." the coordinating "and" binds to the
        # first-clause names more strongly
        if then_case and i > first_comma and tokens[i].strip() in ("Ġand", "and"):
            for j in np.where(is_name[:first_comma])[0]:
                row[j] += 0.25
        # later predicate/target tokens look up the second-clause subject
        if s2 is not None and i > s2 and (tokens[i] in trigger or i == n - 1):
            row[s2] += trigger_w
        M[i] = row

    # Special-case handler for "While/When/Then ..., X and Y ..." sentences.
    # Fires only for this pattern; all other weights are left as above.
    if (special or then_case) and first_comma is not None:
        first_names = np.where(is_name[:first_comma])[0]
        is_sep = [t.strip() in (",", "Ġ,", ".", "Ġ.") for t in tokens]
        for i in range(first_comma + 1, n):
            # the subordinate/adverbial sink is partly shared with clause-1 names
            M[i, 0] = max(0.0, M[i, 0] - 0.15)
            if len(first_names):
                # coordinating "and" and later clause-2 tokens pull on clause-1 names
                if tokens[i].strip() in ("Ġand", "and"):
                    M[i, first_names] += 0.2
        # clause-boundary punctuation attends to clause-1 names and "and"
        for i in range(n):
            if is_sep[i] and (i == first_comma or (boundary is not None and i == boundary)):
                if len(first_names):
                    M[i, first_names] += 0.1
                for j in range(first_comma):
                    if tokens[j].strip() in ("Ġand", "and", "Ġwere", "Ġwas"):
                        M[i, j] += 0.05

    # Refinement for the While/When/Then patterns (fires only here).
    if (special or then_case) and first_comma is not None:
        # "X and Y" inside the first clause: the "and" binds to the
        # preceding names (the real head does this for "While X and Y ...")
        for i in range(first_comma):
            if tokens[i].strip() in ("Ġand", "and"):
                prev_names = np.where(is_name[:i])[0]
                if len(prev_names):
                    M[i, prev_names] += 0.25
        # name-to-name attention is much weaker than the original weights
        for i in range(n):
            if is_name[i]:
                for j in np.where(is_name[:i])[0]:
                    M[i, j] = max(0.0, M[i, j] - 0.1)
        # "Then" sentences: after a sentence-internal period, the
        # sentence-initial sink is shared more with other tokens
        if then_case and period_idx and boundary is not None:
            for i in range(boundary + 1, n):
                M[i, 0] = max(0.0, M[i, 0] - 0.2)

    # NEW: "Then, X and Y ... . Z ..." sentences. The clause-1 names sit
    # AFTER the first comma, so the first_names lookups above miss them.
    # Recover them here and route "and", the period, and the post-period
    # tokens toward them (taking a bit of mass from the sentence-initial sink).
    if then_case and period_idx and boundary is not None:
        c1 = np.array([j for j in range(first_comma + 1, boundary) if is_name[j]],
                      dtype=int)
        if len(c1):
            for i in range(first_comma + 1, boundary):
                if tokens[i].strip() in ("Ġand", "and"):
                    prev_c1 = c1[c1 < i]
                    if len(prev_c1):
                        M[i, prev_c1] += 0.25
            for i in range(boundary, n):
                M[i, 0] = max(0.0, M[i, 0] - 0.15)
                M[i, c1] += 0.1

    M = apply_causal_mask(M)
    return tokens, make_row_stochastic(M)
