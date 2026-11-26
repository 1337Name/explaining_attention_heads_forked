def predict_attention_map(sentence: str, tokenizer):
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    if n == 0:
        return tokens, np.zeros((0, 0))

    # Identify proper-noun-like tokens (names) via spaCy alignment
    try:
        aligned = align_tokens_to_spacy(sentence, tokens, tokenizer)
        doc = spacy_parse(sentence)
        is_propn = []
        for idxs in aligned:
            is_propn.append(any(doc[k].pos_ == "PROPN" for k in idxs))
    except Exception:
        is_propn = [False] * n

    # Fallback / reinforcement: capitalized word pieces not at sentence start
    for i, t in enumerate(tokens):
        clean = t.lstrip("\u0120")
        if i > 0 and clean[:1].isupper() and t.startswith("\u0120"):
            is_propn[i] = True

    names = [i for i in range(1, n) if is_propn[i] and tokens[i].lstrip("\u0120").isalpha()]

    # Locate end of first sentence (first token ending in '.')
    period = None
    for i, t in enumerate(tokens):
        if t.endswith(".") or t == ".":
            period = i
            break

    # Special-case handler: sentence opens with a subordinator ("While"/"When")
    # and its first clause ends at a comma instead of a period.
    special = False
    if n > 1 and names and tokens[0].lstrip("\u0120") in (
            "While", "When", "As", "After", "Before", "Once", "Since"):
        comma = None
        for i, t in enumerate(tokens):
            if t.endswith(",") or t == ",":
                comma = i
                break
        if comma is not None:
            special = True
            period = comma

    # Added special case: sentence opens with a discourse adverb ("Then, ...")
    intro = False
    if (not special and n > 1 and period is not None and names
            and tokens[0].lstrip("\u0120") in ("Then", "Now", "Later", "Finally", "Soon")):
        intro = True

    # Subject of second sentence: first name after the period/boundary
    subject_str = None
    if period is not None:
        for i in names:
            if i > period:
                subject_str = tokens[i]
                break

    # Recipient candidates: names in first sentence that differ from subject
    other_names = [i for i in names if (period is None or i < period)
                   and tokens[i] != subject_str]
    if period is None:
        other_names = names[:]

    # Names located in the first clause/sentence (used by the special cases)
    first_names = [j for j in names if period is not None and j < period]

    recipient_verbs = {"to", "give", "gave", "wanted", "Ġto", "Ġgive", "Ġgave",
                       "Ġwanted", "Ġgiving", "Ġgiven", "."}

    M = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        # Attention sink on first token (stronger in the subordinate-clause pattern)
        sink_w = 0.85 if ((special or intro) and i > 0) else 0.5
        M[i, 0] += sink_w
        # Self attention (reduced in the subordinate-clause pattern)
        self_w = 0.02 if (special or intro) else 0.15
        M[i, i] += self_w
        # Previous token
        if i > 0:
            M[i, i - 1] += 0.05

        # Second-sentence queries attend to the recipient (non-subject) name
        if period is not None and i > period and other_names:
            if special:
                w = 0.6 if tokens[i] in recipient_verbs else 0.3
            else:
                w = 0.35 if tokens[i] in recipient_verbs else 0.15
            share = w / len(other_names)
            for j in other_names:
                M[i, j] += share
            # Subject name also gets a little attention
            if subject_str is not None:
                for j in names:
                    if tokens[j] == subject_str and j < i:
                        M[i, j] += 0.05

        # Queries inside the first sentence attend lightly to names
        elif names:
            for j in names:
                if j <= i:
                    M[i, j] += 0.03

        # "While ..., ..." pattern -- the comma gathers attention from
        # the names in the subordinate clause
        if special and period is not None and i == period and first_names:
            for j in first_names:
                M[i, j] += 0.4 / len(first_names)

        # "Then, ... ." pattern
        if intro and first_names:
            if i == period:
                for j in first_names:
                    M[i, j] += 0.3 / len(first_names)
            elif i > period:
                for j in first_names:
                    M[i, j] += 0.15 / len(first_names)

    # Special case: subordinate-clause opener ("When X and Y ..., Z ... to").
    # Second-sentence queries route most attention to the opening subordinator
    # (position 0); only the recipient-seeking tokens keep a name-directed share.
    # First-clause tokens gain a little attention to the clause's names.
    if special and period is not None:
        for i in range(n):
            if i > period:
                if tokens[i] in recipient_verbs:
                    M[i, 0] += 0.3
                else:
                    if other_names:
                        M[i, other_names] *= 0.4
                    M[i, 0] += 0.5
            elif first_names and i > 0:
                for j in first_names:
                    if j <= i:
                        M[i, j] += 0.1 / len(first_names)

    # Added refinement for the subordinate-clause pattern only:
    # (a) the opening subordinator is over-weighted by the second-clause
    #     queries, so scale that sink down;
    # (b) first-clause tokens attend more strongly to the subordinator;
    # (c) second-clause determiners look back at first-clause content nouns
    #     (the objects that get re-referenced, e.g. "give the ring").
    if special and period is not None:
        function_words = {"and", "were", "was", "a", "an", "the", "to", "at",
                          "got", "of", "in", "on", "with", "for"}
        content_first = [k for k in range(1, period)
                         if tokens[k].lstrip("\u0120").isalpha()
                         and k not in names
                         and tokens[k].lstrip("\u0120").lower() not in function_words]
        for i in range(n):
            if i > period:
                if tokens[i] in recipient_verbs:
                    M[i, 0] *= 0.6
                else:
                    M[i, 0] *= 0.7
                if tokens[i] in ("Ġthe", "Ġa") and content_first:
                    for k in content_first:
                        M[i, k] += 0.3 / len(content_first)
            elif 0 < i <= period and tokens[i] != "Ġand":
                M[i, 0] += 0.15

    M = apply_causal_mask(M)
    M = make_row_stochastic(M)
    return tokens, M
