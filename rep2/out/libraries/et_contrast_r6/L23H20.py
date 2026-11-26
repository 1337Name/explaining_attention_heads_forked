def predict_attention_map(sentence: str, tokenizer):
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    if n == 0:
        return tokens, np.zeros((0, 0))

    # Coarse POS per model token via spaCy alignment
    doc = spacy_parse(sentence)
    doc_map = align_tokens_to_spacy(sentence, tokens, tokenizer)
    pos = []
    for sids in doc_map:
        pos.append(doc[sids[0]].pos_ if sids else None)

    is_noun = [p in ("NOUN", "PROPN") for p in pos]
    is_verbal = [p in ("AUX", "VERB") for p in pos]
    # Normalized surface form for repetition detection (strip SentencePiece marker, lowercase)
    norm = [t.lstrip("\u2581").lower() for t in tokens]

    raw = np.zeros((n, n), dtype=np.float64)
    raw[0, 0] = 1.0

    verbal_seen = 0
    for i in range(1, n):
        row = np.zeros(n)

        # Verbal token in a repeated clause: bind to nearest preceding noun
        nearest_noun = None
        if is_verbal[i] and verbal_seen > 0:
            for j in range(i - 1, 0, -1):
                if is_noun[j]:
                    nearest_noun = j
                    break

        if nearest_noun is not None:
            # Noun-binding case: BOS keeps a fixed share, rest goes mostly to the noun
            bos_share = 0.37
            rem = 1.0 - bos_share
            row[nearest_noun] += rem * 0.6
            spread = rem * 0.4
            row[i - 1] += spread * 0.0
            row[1:i + 1] += spread / i
        else:
            # General case: BOS is the default sink for most queries
            bos_share = 0.7
            rem = 1.0 - bos_share
            # Previous-token attention
            row[i - 1] += rem * 0.15
            # Earlier identical tokens (repetition), recency-weighted
            prev_same = [j for j in range(1, i - 1) if norm[j] == norm[i] and norm[i] != ""]
            rep_mass = rem * 0.10
            if prev_same:
                weights = np.array([1.0 / (i - j) for j in prev_same])
                weights = weights / weights.sum()
                for w, j in zip(weights, prev_same):
                    row[j] += rep_mass * w
            else:
                row[i - 1] += rep_mass
            # Remaining mass diffuses over the visible context
            diffuse = rem * 0.75 - rep_mass * 0.0
            row[1:i + 1] += diffuse / i
            # Verbals without a noun binding keep a small pull toward the nearest noun
            if is_verbal[i]:
                for j in range(i - 1, 0, -1):
                    if is_noun[j]:
                        row[j] += rem * 0.05
                        break

        row[0] += bos_share
        raw[i, :] = row
        if is_verbal[i]:
            verbal_seen += 1

    M = make_row_stochastic(apply_causal_mask(raw))
    return tokens, M
