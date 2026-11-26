def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    M = np.zeros((n, n), dtype=np.float64)
    if n == 0:
        return tokens, M
    M[0, 0] = 1.0

    # spaCy part-of-speech for each model token (via character-span alignment)
    doc = _get_nlp()(sentence)
    aligned = align_tokens_to_spacy(sentence, tokens, tokenizer)
    pos_sets = []
    for sids in aligned:
        pos_sets.append({doc[k].pos_ for k in sids if k < len(doc)})

    def norm(t):
        return t.lstrip("\u0120").lower()

    def has_letter(t):
        return any(c.isalpha() for c in t)

    FUNCTION_POS = {"DET", "ADP", "AUX", "PART", "PRON", "CCONJ", "SCONJ",
                    "PUNCT", "SPACE", "SYM", "X"}

    def role(i):
        """'propn', 'noun', 'content', or None (function/punctuation)."""
        p = pos_sets[i]
        if not has_letter(tokens[i]):
            return None
        if "PROPN" in p:
            return "propn"
        if "NOUN" in p:
            return "noun"
        if p and not (p <= FUNCTION_POS):
            return "content"   # verbs, adjectives, adverbs, numerals, ...
        return None

    for i in range(1, n):
        r = role(i)
        key = norm(tokens[i])
        prev = []
        if r in ("propn", "noun") and key:
            prev = [j for j in range(i)
                    if norm(tokens[j]) == key and role(j) in ("propn", "noun")]

        if r == "propn" and prev:
            # repeated name: points back to its earlier mention, some sink mass
            M[i, prev[-1]] += 0.66
            M[i, 0] += 0.25
            M[i, i] += 0.05
            M[i, i - 1] += 0.04
        elif r == "noun" and prev:
            # repeated common noun: split between sentence start and earlier copy
            M[i, prev[-1]] += 0.42
            M[i, 0] += 0.47
            M[i, i] += 0.08
            M[i, i - 1] += 0.03
        elif r == "propn":
            # first-mention name: sink + partial self
            M[i, 0] += 0.88
            M[i, i] += 0.10
            M[i, i - 1] += 0.02
        elif r == "noun":
            M[i, 0] += 0.88
            M[i, i] += 0.10
            M[i, i - 1] += 0.02
        elif r == "content":
            # content verbs/adjectives: sink with a self-component
            M[i, 0] += 0.89
            M[i, i] += 0.09
            M[i, i - 1] += 0.02
        else:
            # function words / punctuation: sink with local residual
            M[i, 0] += 0.93
            M[i, i - 1] += 0.07

    M = apply_causal_mask(M)
    return tokens, make_row_stochastic(M)
