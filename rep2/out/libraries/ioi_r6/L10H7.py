def predict_attention_map(sentence: str, tokenizer):
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    if n == 0:
        return tokens, np.zeros((0, 0))

    doc = _get_nlp()(sentence)
    align = align_tokens_to_spacy(sentence, tokens, tokenizer)

    # Proper-noun token indices (model-level), with their surface strings
    name_idx = []
    name_str = {}
    for i in range(n):
        if any(doc[k].pos_ == "PROPN" for k in align[i]):
            name_idx.append(i)
            name_str[i] = tokens[i].replace("\u0120", "").strip()

    # First name and the second *distinct* name (likely the recipient)
    first_name = name_idx[0] if name_idx else None
    second_name = None
    if first_name is not None:
        first_str = name_str[first_name]
        for j in name_idx[1:]:
            if name_str[j] != first_str:
                second_name = j
                break
    if second_name is None:
        second_name = first_name

    recipient_words = {"to", "gave", "give", "giving", "gives"}
    link_words = {"and", "had", "went", "said", "were"}

    words = [tokens[i].replace("\u0120", "").strip().lower() for i in range(n)]

    # --- Special case: "A ... B <verb> ... to" where the final clause's
    # subject is B and the recipient is the earlier name that differs from B.
    pattern = False
    rec_name = None
    last_to = None
    if n > 0 and words[n - 1] == "to" and len(name_idx) >= 2:
        last_to = n - 1
        subj_str = name_str[name_idx[-1]]
        for j in name_idx:
            if j < last_to and name_str[j] != subj_str:
                rec_name = j
                break
        if rec_name is not None:
            pattern = True

    # --- Subject of the final clause (last name) and its first mention
    subj_idx = None
    subj_first = None
    if pattern:
        subj_idx = name_idx[-1]
        subj_str_f = name_str[subj_idx]
        for j in name_idx:
            if name_str[j] == subj_str_f:
                subj_first = j
                break

    # --- New: locate the object noun (first direct object that is not a name)
    obj_idx = None
    if pattern:
        for i2 in range(1, n):
            if i2 in name_str:
                continue
            if any(doc[k].dep_ == "dobj" for k in align[i2]):
                obj_idx = i2
                break

    M = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        word = words[i]

        # Attention sink on the first token
        M[i, 0] += 0.40
        # Self and previous-token attention
        M[i, i] += 0.15
        if i > 0:
            M[i, i - 1] += 0.05

        # Earlier names get a modest share
        for j in name_idx:
            if j <= i and j != i:
                M[i, j] += 0.03

        if pattern:
            # Stronger sink, weaker self-attention (matches observed head behavior)
            if i > 0:
                M[i, 0] += 0.40
            M[i, i] -= 0.13
            # Only the final recipient "to" and the transfer verb look at the recipient
            if i == last_to and rec_name <= i:
                M[i, rec_name] += 0.45
            elif word in {"give", "gave"} and rec_name <= i:
                M[i, rec_name] += 0.30
            # Infinitive "to" (not the final one) attends to the sink, not a name
        else:
            # Recipient-directed attention from "to"/"gave"
            if word in recipient_words and second_name is not None and second_name <= i:
                M[i, second_name] += 0.45
            elif word in recipient_words and first_name is not None:
                M[i, first_name] += 0.20

        # Linking words attend to the first name
        if word in link_words and first_name is not None and first_name <= i:
            M[i, first_name] += 0.15

        # Names attend to the first name (subject-tracking)
        if i in name_str and first_name is not None and first_name <= i:
            M[i, first_name] += 0.10

        # --- Targeted refinement for the "A and B ... B <verb> ... to" frame.
        # Only fires when `pattern` is detected; everything above is unchanged.
        if pattern and i > 0:
            # Final recipient "to": move part of the sink mass onto the recipient
            if i == last_to and rec_name <= i:
                M[i, 0] -= 0.35
                M[i, rec_name] += 0.35
            # Transfer verb: partially shift sink mass to the recipient
            elif word in {"give", "gave"} and rec_name <= i:
                M[i, 0] -= 0.20
                M[i, rec_name] += 0.15
            # Clause punctuation: weaker sink, spread attention over earlier names
            elif word in {",", "."}:
                M[i, 0] -= 0.40
                for j in name_idx:
                    if j <= i and j != i:
                        M[i, j] += 0.12

        # --- Added special-case handler (fires only inside the pattern frame).
        if pattern and i > 0:
            # Determiner directly after the transfer verb ("give the ..."):
            # look back at the object noun introduced earlier, away from the sink.
            if (word == "the" and i - 1 >= 0 and words[i - 1] in {"give", "gave"}
                    and obj_idx is not None and obj_idx < i):
                M[i, 0] -= 0.30
                M[i, obj_idx] += 0.60
            # Final "to" and transfer verb: extra push toward the recipient
            if i == last_to and rec_name <= i:
                M[i, 0] -= 0.20
                M[i, rec_name] += 0.25
            elif word in {"give", "gave"} and rec_name <= i:
                M[i, 0] -= 0.15
                M[i, rec_name] += 0.20
            # Punctuation: extra attention to the recipient name
            elif word in {",", "."} and rec_name <= i:
                M[i, rec_name] += 0.15

        # --- Added pattern-only refinement (fires only inside the pattern frame).
        if pattern and i > 0:
            # "and" links back to the first name more strongly, with less sink
            if word == "and" and first_name is not None and first_name <= i:
                M[i, 0] -= 0.25
                M[i, first_name] += 0.25
            # Clause punctuation looks back at the subject's first mention
            if word in {",", "."} and subj_first is not None and subj_first <= i:
                M[i, subj_first] += 0.20
            # Transfer verb looks back at the subject (last name before it)
            if word in {"give", "gave"} and subj_idx is not None and subj_idx <= i:
                M[i, subj_idx] += 0.20
            # Infinitive "to" keeps some self-attention
            if word == "to" and i != last_to:
                M[i, i] += 0.10
            # Final "to": slightly less sink, slightly more recipient
            if i == last_to and rec_name <= i:
                M[i, 0] -= 0.10
                M[i, rec_name] += 0.10

        # --- NEW: subject-tracking via the subject's first mention.
        # Fires only inside the pattern frame.
        if pattern and i > 0 and subj_first is not None:
            # Later mentions of names move their "subject-tracking" share from
            # the first name in the sentence to the subject's first mention.
            if (i in name_str and first_name is not None and first_name != subj_first
                    and first_name <= i and subj_first < i):
                M[i, first_name] -= 0.10
                M[i, subj_first] += 0.10
            # Transfer verb: look back at the subject's first mention, with less sink
            if word in {"give", "gave"} and subj_first <= i:
                M[i, 0] -= 0.15
                M[i, subj_first] += 0.25
            # Final "to": also attend to the subject's first mention, with less sink
            if i == last_to and subj_first <= i:
                M[i, 0] -= 0.15
                M[i, subj_first] += 0.20

    M = np.maximum(M, 0.0)
    M = apply_causal_mask(M)
    M = make_row_stochastic(M)
    return tokens, M
