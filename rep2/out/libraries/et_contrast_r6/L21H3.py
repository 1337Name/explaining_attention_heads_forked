def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    if n == 0:
        return tokens, np.zeros((0, 0))

    def clean(t):
        return t.lstrip("\u2581").strip()

    # Baseline: strong attention sink on the first token, very weak previous-token
    # attention, and a small diffuse remainder over the causal prefix.
    m = np.zeros((n, n), dtype=np.float64)
    m[0, 0] = 1.0
    for i in range(1, n):
        m[i, 0] = 0.90
        m[i, i - 1] += 0.03
        m[i, : i + 1] += 0.07 / (i + 1)

    # Locate the queried label: the token after the last repeated "<cue> <label>" pattern.
    box_positions = [i for i, t in enumerate(tokens) if clean(t) == "Box" and i + 1 < n - 1]
    match_noun = None
    if box_positions and n >= 4:
        last_box = box_positions[-1]
        query_label = clean(tokens[last_box + 1])
        earlier = [b for b in box_positions[:-1] if clean(tokens[b + 1]) == query_label]
        if earlier:
            k = earlier[-1]
            seg_start = 0
            for j in range(k - 1, -1, -1):
                if clean(tokens[j]) == ",":
                    seg_start = j + 1
                    break
            try:
                alignment = align_tokens_to_spacy(sentence, tokens, tokenizer)
                doc = spacy_parse(sentence)
                for j in range(seg_start, k):
                    for si in alignment[j]:
                        if si < len(doc) and doc[si].pos_ in ("NOUN", "PROPN"):
                            match_noun = j
                            break
                    if match_noun is not None:
                        break
            except Exception:
                match_noun = None
            if match_noun is None:
                for j in range(seg_start, k):
                    c = clean(tokens[j])
                    if c and c.isalpha() and c.lower() not in ("the", "is", "in", "a", "an"):
                        match_noun = j
                        break

    if match_noun is not None:
        # Candidate items: model-token positions of subject nouns (other than the match).
        subj_tokens = set()
        try:
            doc = spacy_parse(sentence)
            spacy_to_tok = align_spacy_to_tokens(sentence, tokens, tokenizer)
            for w in doc:
                if w.pos_ in ("NOUN", "PROPN") and w.dep_ in ("nsubj", "nsubjpass"):
                    if spacy_to_tok[w.i]:
                        subj_tokens.add(spacy_to_tok[w.i][-1])
        except Exception:
            subj_tokens = set()
        others = sorted(j for j in subj_tokens
                        if j != match_noun and j < n - 2 and j > 0)

        last = n - 1
        # Final query token: the matched item dominates, the other items share
        # a smaller diffuse mass, and the sink keeps a modest share.
        row = np.zeros(n)
        row[0] = 0.10
        row[match_noun] += 0.45
        if others:
            for j in others:
                row[j] += 0.30 / len(others)
        else:
            row[0] += 0.30
        row[last - 1] += 0.02
        m[last] = row

        # Penultimate token: mostly sink, with partial retrieval of the match.
        if n >= 2:
            row2 = np.zeros(n)
            row2[0] = 0.80
            row2[match_noun] += 0.10
            row2[n - 2] += 0.10
            m[n - 2] = row2

    m = apply_causal_mask(m)
    m = make_row_stochastic(m)
    return tokens, m
