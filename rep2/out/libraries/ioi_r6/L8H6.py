def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    if n == 0:
        return tokens, np.zeros((0, 0))

    def clean(t):
        return t.lstrip("\u0120").strip()

    words = [clean(t) for t in tokens]

    # Name-like tokens: capitalized word pieces (not the first token)
    is_name = [
        i > 0 and len(words[i]) > 1 and words[i][0].isupper() and words[i].isalpha()
        for i in range(n)
    ]

    # Track occurrences of each name
    name_occ = {}
    for i in range(n):
        if is_name[i]:
            name_occ.setdefault(words[i], []).append(i)

    # Repeated names (appear at least twice) -> likely subject of final clause
    repeated = {k: v for k, v in name_occ.items() if len(v) >= 2}

    # Start of final clause: last sentence-internal boundary (period or comma-clause)
    boundary = 0
    for i in range(n):
        if words[i] in (".", "!", "?"):
            boundary = i

    # Special case: sentence opens with a subordinating clause and contains a
    # repeated name.
    OPENERS = ("Then", "When", "After", "Before", "While", "Once", "Since", "Because", "If")
    opener = n > 0 and words[0] in OPENERS
    comma_idx = 0
    if opener:
        for i in range(1, n):
            if words[i] == ",":
                comma_idx = i
                break
    split = max(boundary, comma_idx) if opener else boundary
    special = opener and len(repeated) > 0 and split > 0

    # Special case: for post-split tokens, the most recent repeated-name mention
    # after the split point that precedes token i
    post_subj = {}
    if special:
        for i in range(split + 1, n):
            cands = [j for occ in repeated.values() for j in occ if split < j < i]
            if cands:
                post_subj[i] = max(cands)

    # Special case: within the final clause, only the last (prediction) token
    # keeps pulling toward the subject; intermediate tokens return to the
    # first-token sink.
    subject_only_last = special and (n - 1) in post_subj

    L = np.full((n, n), -1e9, dtype=np.float64)

    for i in range(n):
        if special and i > split:
            if i in post_subj and i != n - 1 and not is_name[i]:
                # Intermediate final-clause tokens: strong sink, no subject pull
                # (sink lowered 5.0 -> 4.0: over-predicted sink on "the"/"ring")
                L[i, 0] = 4.0
            else:
                # Final clause: weaker sink when a post-split subject is available
                L[i, 0] = 1.5 if i in post_subj else 2.0
        elif special:
            # Opening clause: strong sink on first token, no subject pull
            L[i, 0] = 3.5
        else:
            # Attention sink on first token
            L[i, 0] = 2.0
        # Self attention
        L[i, i] = max(L[i, i], 1.0)
        # Previous-token pattern for conjunctions/commas
        if words[i] in ("and", ",") and i > 0:
            L[i, i - 1] = max(L[i, i - 1], 2.5)
        # Names attend to earlier mentions of the same name
        # (suppressed in the special case after the split point)
        if is_name[i] and not (special and i > split):
            prev = [j for j in name_occ[words[i]] if j < i]
            for j in prev:
                L[i, j] = max(L[i, j], 3.0)
        # Subject attention
        if special:
            # Special case: only the final prediction token attends to the subject
            if i in post_subj and (i == n - 1 or is_name[i]):
                j = post_subj[i]
                L[i, j] = max(L[i, j], 3.0)
        elif i > boundary and i > 0:
            # Later tokens attend to the repeated subject name
            subj_candidates = []
            for name, occ in repeated.items():
                earlier = [j for j in occ if j < i and j > 0]
                if earlier:
                    subj_candidates.append(earlier[-1])
            if subj_candidates:
                subj = max(subj_candidates)
                L[i, subj] = max(L[i, subj], 3.0)
        # Tokens after the first name in a clause link back to the preceding name
        if i > 0 and not is_name[i]:
            prev_names = [j for j in range(i) if is_name[j]]
            if prev_names:
                L[i, prev_names[-1]] = max(L[i, prev_names[-1]], 0.5)

    # --- Special-case handler (only fires for the opener/repeated-name pattern) ---
    if special:
        # Verb POS per model token via spaCy alignment (fallback: none)
        try:
            doc = spacy_parse(sentence)
            al = align_tokens_to_spacy(sentence, tokens, tokenizer)
            is_verb = [
                any(s < len(doc) and doc[s].pos_ == "VERB" for s in al[i])
                for i in range(n)
            ]
        except Exception:
            is_verb = [False] * n

        for i in range(1, n):
            # Opening clause: "and" and the following second name link back
            # to the first name of the pair
            if i <= split and words[i] == "and":
                prev_names = [j for j in range(i) if is_name[j]]
                if prev_names:
                    # Stronger pull to the first name; weaker sink on "and"
                    L[i, prev_names[-1]] = max(L[i, prev_names[-1]], 4.0)
                    L[i, 0] = 1.5
            if i <= split and is_name[i] and i >= 2 and words[i - 1] == "and":
                L[i, i - 1] = max(L[i, i - 1], 2.5)

        # Final-clause verbs (not the prediction token) pull toward the
        # post-split subject and keep a strong sink on the first token
        for i, j in post_subj.items():
            if i != n - 1 and is_verb[i] and not is_name[i]:
                L[i, 0] = 5.0
                L[i, j] = max(L[i, j], 3.5)

        # --- Added: final-clause refinements (only for this pattern) ---
        # (a) Post-split verbs lean harder on the subject and a bit less on the
        #     first-token sink (the original over-predicted the sink on "give").
        for i, j in post_subj.items():
            if i != n - 1 and is_verb[i] and not is_name[i]:
                L[i, 0] = 4.0
                L[i, j] = max(L[i, j], 4.5)

        # (b) Post-split subject names weakly attend back to the clause boundary.
        for i in range(split + 1, n):
            if is_name[i]:
                L[i, split] = max(L[i, split], 1.5)

        # (c) The comma closing the opening clause attends to the first name and
        #     recent opening-clause content, not to the preceding token.
        if words[split] == "," and split > 0:
            first_names = [j for j in range(split) if is_name[j]]
            L[split, split - 1] = 0.5
            if first_names:
                L[split, first_names[0]] = max(L[split, first_names[0]], 2.5)
            for j in range(max(1, split - 6), split - 1):
                L[split, j] = max(L[split, j], 1.0)
            L[split, 0] = 2.0

    # Causal softmax over allowed positions
    mask = np.tril(np.ones((n, n), dtype=bool))
    L = np.where(mask, L, -1e9)
    L = L - L.max(axis=1, keepdims=True)
    E = np.exp(L) * mask
    A = E / E.sum(axis=1, keepdims=True)

    A = apply_causal_mask(A)
    A = make_row_stochastic(A)
    return tokens, A
