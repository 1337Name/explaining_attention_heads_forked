def predict_attention_map(sentence: str, tokenizer):
    import string
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    M = np.zeros((n, n), dtype=np.float64)
    if n == 0:
        return tokens, M

    def norm(t):
        return t.replace("\u2581", "").strip().lower()

    def is_punct(t):
        s = norm(t)
        return len(s) > 0 and all(c in string.punctuation for c in s)

    def is_capitalized(t):
        s = t.replace("\u2581", "").strip()
        return len(s) > 0 and s[0].isupper()

    def is_sentence_end(t):
        return norm(t) in {".", "!", "?"}

    norm_toks = [norm(t) for t in tokens]

    # Coarse part-of-speech per model token, from spaCy alignment.
    doc = spacy_parse(sentence)
    aligned = align_tokens_to_spacy(sentence, tokens, tokenizer)
    pos = []
    for sids in aligned:
        pos.append(doc[sids[0]].pos_ if sids else "X")

    FUNCTION_POS = {"DET", "ADP", "AUX", "PUNCT", "PART", "CCONJ", "SCONJ", "PRON"}
    adp_idx = [j for j in range(1, n) if pos[j] == "ADP"]

    M[0, 0] = 1.0
    for i in range(1, n):
        prev = tokens[i - 1]
        # Earlier occurrences of the same surface item (excluding the sink).
        matches = [j for j in range(1, i) if norm_toks[i] and norm_toks[j] == norm_toks[i]]
        content = pos[i] not in FUNCTION_POS and not is_punct(tokens[i])

        if is_sentence_end(prev) and is_capitalized(tokens[i]):
            # Capitalized item starting a new sentence: weaker sink, spread
            # over earlier capitalized tokens (item/label positions).
            sink = 0.50
            cands = [j for j in range(1, i) if is_capitalized(tokens[j])]
            M[i, 0] += sink
            if cands:
                for j in cands:
                    M[i, j] += (1.0 - sink) / len(cands)
            else:
                M[i, i - 1] += 1.0 - sink

        elif pos[i] == "DET" and not is_punct(prev):
            # Determiner after a non-punctuation token: look back at prepositions.
            sink = 0.75
            M[i, 0] += sink
            cands = [j for j in adp_idx if j < i]
            if cands:
                for j in cands:
                    M[i, j] += (1.0 - sink) / len(cands)
            else:
                M[i, i - 1] += 1.0 - sink

        elif matches and content:
            # Repeated content word: small lookup at the token that followed
            # the earlier occurrence; the rest stays on the sink.
            sink = 0.90
            M[i, 0] += sink
            per = (1.0 - sink) / len(matches)
            for j in matches:
                k = j + 1 if j + 1 < i else i - 1
                M[i, k] += per

        else:
            # Default: almost all mass on the first-token sink, small remainder
            # on the preceding token.
            sink = 0.92
            M[i, 0] += sink
            M[i, i - 1] += 1.0 - sink

    M = apply_causal_mask(M)
    M = make_row_stochastic(M)
    return tokens, M
