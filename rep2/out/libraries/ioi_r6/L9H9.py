def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    if n == 0:
        return tokens, np.zeros((0, 0))

    # Map model tokens to spaCy tokens to locate person names (PROPN).
    doc = spacy_parse(sentence)
    fwd = align_tokens_to_spacy(sentence, tokens, tokenizer)
    propn_spacy = {w.i: w.text for w in doc if w.pos_ == "PROPN" or w.ent_type_ == "PERSON"}

    name_tokens = {}  # spaCy text -> list of model token indices
    for ti, sids in enumerate(fwd):
        for si in sids:
            if si in propn_spacy:
                name_tokens.setdefault(propn_spacy[si], []).append(ti)

    M = np.zeros((n, n), dtype=np.float64)

    # Baseline: first-token sink, self, and a bit of previous-token attention.
    for i in range(n):
        M[i, 0] += 0.5
        M[i, i] += 0.15
        if i > 0:
            M[i, i - 1] += 0.05

    names = list(name_tokens.keys())  # ordered by first occurrence in doc
    if len(names) >= 2:
        A, B = names[0], names[1]
        # Subject of the final clause: the most recently mentioned name.
        last_name_idx = max(
            (ti for nm in names for ti in name_tokens[nm]), default=None
        )
        subj = None
        if last_name_idx is not None:
            for nm in names:
                if last_name_idx in name_tokens[nm]:
                    subj = nm
                    break
        io = B if subj == A else A
        io_idx = name_tokens.get(io, [])
        subj_idx = name_tokens.get(subj, []) if subj else []

        # Start of the second clause (after first sentence-internal boundary, roughly
        # the position of the repeated subject).
        second_start = max(subj_idx) if subj_idx else n // 2
        for i in range(n):
            # Names and later-clause tokens look toward the indirect-object name.
            if i >= second_start:
                for j in io_idx:
                    if j <= i:
                        M[i, j] += 1.0
                for j in subj_idx:
                    if j <= i:
                        M[i, j] += 0.2
            # Non-name tokens in the first clause attend more to the first name.
            elif i in sum(name_tokens.values(), []):
                M[i, 0] += 0.5

        # Special case: in the second clause, nearly all tokens dump attention onto
        # the first-token sink, with trace weight on the IO name. The final token
        # is the exception and keeps IO attention.
        for i in range(second_start, n - 1):
            M[i, :] = 0.0
            M[i, 0] = 1.0
            for j in io_idx:
                if j <= i:
                    M[i, j] += 0.05

        # Added special case A: the first clause is sink-dominated. Almost all
        # tokens before the repeated subject send ~all attention to position 0,
        # with only a trace of self-attention.
        for i in range(1, second_start):
            M[i, :] = 0.0
            M[i, 0] = 0.97
            M[i, i] = 0.01

        # Added special case B: in the second clause, the transfer verb
        # ("give"/"gave") looks substantially at the indirect-object name,
        # not just at the sink.
        give_forms = {"give", "gave", "giving", "gives"}
        for i in range(second_start, n - 1):
            word = tokens[i].lstrip("\u0120").lower()
            valid_io = [j for j in io_idx if j <= i]
            if word in give_forms and valid_io:
                M[i, :] = 0.0
                M[i, 0] = 0.5
                for j in valid_io:
                    M[i, j] += 0.5 / len(valid_io)

        # Targeted case C: a clause-boundary comma in the first clause, once a name
        # has been mentioned, splits its attention between the sink and the
        # names already introduced (instead of sending nearly all to the sink).
        for i in range(1, second_start):
            if tokens[i].lstrip("\u0120") != ",":
                continue
            prior_names = [j for nm in names for j in name_tokens[nm] if j < i]
            if prior_names:
                M[i, :] = 0.0
                M[i, 0] = 0.55
                for j in prior_names:
                    M[i, j] += 0.45 / len(prior_names)

        # Targeted case D: the final token (the trailing "to" in the
        # ditransitive frame) puts most of its attention on the indirect-object
        # name, with a smaller sink share.
        if n - 1 >= second_start and io_idx:
            i = n - 1
            M[i, :] = 0.0
            M[i, 0] = 0.2
            for j in io_idx:
                M[i, j] += 0.8 / len(io_idx)

        # Added special case E: the giver (subject) name also receives attention
        # from the transfer verb and the final "to" in the second clause, and the
        # conjunction "and" in the first clause looks weakly at the first name.
        # Only additive nudges on top of the rows above; rows are renormalized.
        if subj_idx:
            for i in range(second_start, n):
                word = tokens[i].lstrip("\u0120").lower()
                subj_valid = [j for j in subj_idx if j <= i]
                if not subj_valid:
                    continue
                if word in give_forms:
                    for j in subj_valid:
                        M[i, j] += 0.2 / len(subj_valid)
                elif i == n - 1:
                    for j in subj_valid:
                        M[i, j] += 0.15 / len(subj_valid)

        if name_tokens.get(A):
            a_first = min(name_tokens[A])
            for i in range(1, second_start):
                if tokens[i].lstrip("\u0120").lower() == "and" and a_first <= i:
                    M[i, a_first] += 0.08

        # Targeted case F (added): sharpen the rows that the original under-weights
        # toward the indirect-object name, and split the sentence-internal period
        # between the sink and the names introduced so far.
        # F1: transfer verb in the second clause -> mostly IO name, less sink,
        #     and no subject leakage (overrides the rows set above).
        # F2: final token -> mostly IO name, with a smaller sink share.
        for i in range(second_start, n):
            word = tokens[i].lstrip("\u0120").lower()
            valid_io = [j for j in io_idx if j <= i]
            if not valid_io:
                continue
            if word in give_forms and i < n - 1:
                M[i, :] = 0.0
                M[i, 0] = 0.25
                for j in valid_io:
                    M[i, j] += 0.7 / len(valid_io)
            elif i == n - 1:
                M[i, :] = 0.0
                M[i, 0] = 0.15
                for j in valid_io:
                    M[i, j] += 0.85 / len(valid_io)

        # F3: sentence-internal period in the first clause -> sink plus a split
        #     across the names mentioned so far (instead of nearly all sink).
        prior_all = sorted({j for nm in names for j in name_tokens[nm]})
        for i in range(1, second_start):
            if tokens[i].lstrip("\u0120") != ".":
                continue
            prior = [j for j in prior_all if j < i]
            if prior:
                M[i, :] = 0.0
                M[i, 0] = 0.42
                for j in prior:
                    M[i, j] += 0.58 / len(prior)

    M = apply_causal_mask(M)
    M = make_row_stochastic(M)
    return tokens, M
