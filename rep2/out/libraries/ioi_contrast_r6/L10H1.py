def predict_attention_map(sentence: str, tokenizer):
    from collections import Counter

    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    doc = spacy_parse(sentence)
    fwd = align_tokens_to_spacy(sentence, tokens, tokenizer)

    clean, pos = [], []
    is_name = np.zeros(n, dtype=bool)
    for i, t in enumerate(tokens):
        c = t.lstrip("\u0120").strip()
        clean.append(c.lower())
        p = ""
        for k in fwd[i]:
            if k < len(doc):
                p = doc[k].pos_
                break
        pos.append(p)
        spacy_propn = any(doc[k].pos_ == "PROPN" for k in fwd[i] if k < len(doc))
        cap = len(c) > 1 and c[0].isupper() and c.isalpha()
        if i > 0 and (spacy_propn or cap):
            is_name[i] = True

    # Number of times each name form occurs in the sentence.
    name_count = Counter(clean[j] for j in range(n) if is_name[j])

    # Index of the first name token that repeats an earlier name (duplicate-subject cue).
    first_rep = None
    seen = set()
    for j in range(1, n):
        if not is_name[j]:
            continue
        if clean[j] in seen:
            first_rep = j
            break
        seen.add(clean[j])

    def shift_strength(i):
        c = clean[i]
        is_punct = c == "" or not c.isalnum()
        if is_punct:
            return 0.45          # clause/sentence boundaries pull on earlier names
        if first_rep is None or i < first_rep:
            return 0.05          # no duplicate yet: mostly sink
        if i == n - 1:
            return 0.40          # final query position reads out the non-repeated name
        if is_name[i]:
            return 0.05
        if pos[i] in ("VERB", "AUX"):
            return 0.08
        return 0.10

    m = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        cand = [j for j in range(1, i + 1) if is_name[j]]
        if not cand:
            m[i, 0] = 1.0
            continue

        is_punct_i = clean[i] == "" or not clean[i].isalnum()

        weights = {}
        for j in cand:
            w = 1.0
            if not is_punct_i:
                # Names that occur once are the non-repeated entity; repeated names are the subject.
                if name_count[clean[j]] > 1:
                    w = 0.25
                # Self-repetition of the same name gets little weight
                if clean[j] == clean[i]:
                    w *= 0.3
            weights[j] = w

        total_w = sum(weights.values())
        mass = shift_strength(i)
        for j, w in weights.items():
            m[i, j] += mass * w / total_w
        m[i, 0] += 1.0 - mass

    m = apply_causal_mask(m)
    m = make_row_stochastic(m)
    return tokens, m
