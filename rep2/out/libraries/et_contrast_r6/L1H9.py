def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    # surface form without SentencePiece space marker; lowercase form for case-insensitive matching
    surf = [t.replace("\u2581", "") for t in tokens]
    low = [s.lower() for s in surf]

    def is_punct(s):
        return len(s) > 0 and not any(ch.isalnum() for ch in s)

    punct = [is_punct(s) for s in surf]

    # spaCy part-of-speech per model token (first overlapping spaCy word)
    doc = spacy_parse(sentence)
    al = align_tokens_to_spacy(sentence, tokens, tokenizer)
    pos = []
    for k in range(n):
        idxs = al[k] if k < len(al) else []
        pos.append(doc[idxs[0]].pos_ if idxs else "X")

    # function-type words copy weakly; content-like words copy strongly
    weak_pos = {"DET", "PRON", "CCONJ", "SCONJ", "PART", "X", "SPACE"}
    # token classes that receive a larger share of the diffuse attention
    function_pos = {"DET", "PRON", "CCONJ", "SCONJ", "PART", "ADP", "AUX", "X", "SPACE"}

    # salience prior of each earlier token as an attention target:
    # punctuation highest, function-like words medium, content words lowest
    prior = np.array(
        [1.0 if punct[j] else (0.6 if pos[j] in function_pos else 0.25) for j in range(n)],
        dtype=np.float64,
    )

    def copy_budget(kind, k):
        # total mass to spread over k earlier identical tokens; saturates with k
        base = {"punct": 0.12, "weak": 0.30, "strong": 0.75}[kind]
        return base * (1.0 - 0.5 ** k)

    M = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        row = np.zeros(i + 1, dtype=np.float64)
        if i == 0:
            row[0] = 1.0
            M[i, :1] = row
            continue

        # 1) attention sink on BOS: strong early, decaying to a floor
        row[0] += 0.10 + 0.45 * np.exp(-i / 10.0)

        # 2) position-1 token gets a smaller decaying share
        row[1] += 0.20 * np.exp(-i / 12.0) + 0.01

        # 3) diffuse attention over earlier non-BOS tokens, weighted by token class
        #    and softly by distance; ramps in over the first few positions
        if i > 1:
            ramp = min(1.0, i / 8.0)
            js = np.arange(1, i)
            w = prior[1:i] * np.exp(-(i - js) / 60.0)
            w = w / w.sum()
            row[1:i] += 0.35 * ramp * w

        # 4) copy / repetition of earlier identical tokens (spread over all occurrences)
        exact = [j for j in range(1, i) if surf[j] and surf[j] == surf[i]]
        ci = [j for j in range(1, i)
              if low[j] and low[j] == low[i] and surf[j] != surf[i]]

        def add_copies(cands, total, scale=40.0):
            if not cands or total <= 0:
                return
            rec = np.array([np.exp(-(i - j) / scale) for j in cands], dtype=np.float64)
            rec /= rec.sum()
            for j, r in zip(cands, rec):
                row[j] += total * r

        if punct[i]:
            kind = "punct"
        elif pos[i] in weak_pos:
            kind = "weak"
        else:
            kind = "strong"

        add_copies(exact, copy_budget(kind, len(exact)))
        # case-only matches are a weak relative of exact copying
        add_copies(ci, 0.05 * (1.0 - 0.5 ** len(ci)) if ci else 0.0, scale=60.0)

        # 5) self component
        row[i] += 0.04

        M[i, : i + 1] = row

    M = apply_causal_mask(M)
    return tokens, make_row_stochastic(M)
