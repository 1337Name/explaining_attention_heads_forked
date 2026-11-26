def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    M = np.zeros((n, n), dtype=np.float64)

    # Spacy-based proper-noun (name) detection, mapped to model tokens
    doc_idx = align_tokens_to_spacy(sentence, tokens, tokenizer)
    doc = spacy_parse(sentence)
    name_like = set()
    for ti, sids in enumerate(doc_idx):
        for si in sids:
            if si < len(doc) and (doc[si].pos_ == "PROPN" or doc[si].ent_type_ == "PERSON"):
                name_like.add(ti)
    names = sorted(name_like)
    # Names in order of first appearance (subject ~ first, other person ~ second)
    first_name = names[0] if names else None
    second_name = None
    for k in names:
        if first_name is not None and tokens[k] != tokens[first_name]:
            second_name = k
            break

    punct = [k for k, t in enumerate(tokens) if t in (",", ".")]
    comma_idx = [k for k in punct if tokens[k] == ","]

    for i in range(n):
        # Sink on the first token (sentence opener like "Then"/"When")
        M[i, 0] += 0.35
        # Self and previous-token attention
        M[i, i] += 0.15
        if i > 0:
            M[i, i - 1] += 0.05
        # Comma attention
        for c in comma_idx:
            if c <= i:
                M[i, c] += 0.08
        # Name attention: base for all earlier names
        for nm in names:
            if nm <= i:
                M[i, nm] += 0.06
        # Later, predictive tokens (after the second clause starts) favor names
        if names and i > names[-1]:
            if first_name is not None and first_name <= i:
                M[i, first_name] += 0.25
            if second_name is not None and second_name <= i:
                M[i, second_name] += 0.20
        # Periods attend to the subject name
        if tokens[i] == "." and first_name is not None:
            M[i, first_name] += 0.15

    # Special case: "When/While X and Y ..., Y verb ..." temporal-clause pattern.
    lead = tokens[0].lstrip("\u0120").lower() if n > 0 else ""
    if lead in ("when", "while") and comma_idx and len(names) >= 2:
        first_comma = comma_idx[0]
        for i in range(first_comma + 1, n):
            M[i, 0] += 0.40
            if second_name is not None and second_name <= i:
                M[i, second_name] += 0.30
        for i in name_like:
            M[i, i] *= 0.4
        for c in comma_idx:
            M[c, 0] *= 0.4
            M[c, c] *= 0.4

    # Added special case: temporal-opener clause ("When/While/Then X and Y ...,
    # ...). Later tokens put much more weight on the opener and the first-mentioned
    # subject, and less on the second name from the first clause. Periods
    # attend to the opener less. Fires only for this pattern.
    if lead in ("when", "while", "then") and comma_idx and len(names) >= 2:
        first_comma = comma_idx[0]
        for i in range(first_comma + 1, n):
            M[i, 0] += 0.45
            if second_name is not None and second_name <= first_comma:
                M[i, second_name] *= 0.3
            if lead in ("when", "while") and first_name is not None and first_name <= i:
                M[i, first_name] += 0.30
            if tokens[i] == ".":
                M[i, 0] *= 0.3
        for c in comma_idx:
            if c > 0:
                M[c, c] *= 0.6

    # New special case: second clause ("..., X decided to give ... to") after the
    # first clause's names. Tokens past the clause boundary shift weight away from
    # the subject name and toward the second-mentioned name, and the first clause
    # gets extra attention to the opener. Fires only for this pattern.
    if lead in ("when", "while", "then") and comma_idx and len(names) >= 2 and second_name is not None:
        after_second = [k for k in punct if k > second_name]
        if after_second:
            b = after_second[0]  # boundary (comma/period) that starts the second clause
            for i in range(first_comma + 1, b + 1):
                M[i, 0] += 0.20
            for i in range(b + 1, n):
                if first_name is not None and first_name != second_name:
                    M[i, first_name] *= 0.35
                M[i, second_name] += 0.35
                M[i, b] += 0.15

    # Recipient-redirect special case: in "When/While/Then X and Y ..., X verb ...
    # to Z", the second-clause subject is the name after the first comma. Later
    # tokens (verb/object/recipient) attend to the *other* first-clause person,
    # not to the name that matches the clause-2 subject. Fires only for this pattern.
    if lead in ("when", "while", "then") and comma_idx and len(names) >= 2:
        first_comma = comma_idx[0]
        clause2_names = [k for k in names if k > first_comma]
        if clause2_names:
            s2 = clause2_names[0]  # subject of the second clause
            other = None
            for k in names:
                if k < first_comma and tokens[k] != tokens[s2]:
                    other = k
                    break
            if other is not None:
                # Opener gets a bit more weight across the first clause tail
                for i in range(first_comma + 1, s2 + 1):
                    M[i, 0] += 0.15
                for i in range(s2 + 1, n):
                    M[i, other] += 0.45
                    # Suppress first-clause names that are not the recipient
                    for k in names:
                        if k < first_comma and k != other:
                            M[i, k] *= 0.3

    M = apply_causal_mask(M)
    M = make_row_stochastic(M)
    return tokens, M
