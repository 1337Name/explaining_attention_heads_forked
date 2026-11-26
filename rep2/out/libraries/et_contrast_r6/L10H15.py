def predict_attention_map(sentence: str, tokenizer):
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    M = np.zeros((n, n), dtype=np.float64)
    if n == 0:
        return tokens, M

    # Part-of-speech per model token (from spaCy, via alignment)
    doc = spacy_parse(sentence)
    aligned = align_tokens_to_spacy(sentence, tokens, tokenizer)
    pos = []
    for sids in aligned:
        if sids:
            pos.append(doc[sids[0]].pos_)
        else:
            pos.append("X")

    # General rule:
    # - Every query sends a substantial share to the BOS sink. Content-like
    #   tokens send more to the sink; function-like tokens send less.
    # - The remaining share goes to the previous token. Function-like tokens
    #   and proper nouns (which are often preceded by a head word such as a
    #   preposition or verb) rely on the previous token more than common nouns.
    # - Self-attention stays a small floor.
    sink_base = {
        "NOUN": 0.74, "PROPN": 0.72, "ADJ": 0.74, "NUM": 0.74, "ADV": 0.70,
        "VERB": 0.66, "DET": 0.60, "AUX": 0.55, "ADP": 0.55, "PUNCT": 0.55,
        "CCONJ": 0.60, "SCONJ": 0.60, "PART": 0.60,
    }
    prev_base = {
        "NOUN": 0.10, "PROPN": 0.18, "ADJ": 0.10, "NUM": 0.12, "ADV": 0.12,
        "VERB": 0.22, "DET": 0.28, "AUX": 0.30, "ADP": 0.32, "PUNCT": 0.35,
        "CCONJ": 0.28, "SCONJ": 0.28, "PART": 0.28,
    }
    default_sink, default_prev = 0.62, 0.22
    self_w = 0.02

    for i in range(n):
        row = np.zeros(n)
        if i == 0:
            row[0] = 1.0
            M[i] = row
            continue

        sink = sink_base.get(pos[i], default_sink)
        prev_w = prev_base.get(pos[i], default_prev)

        # A token right after a punctuation or preposition/auxiliary tends to
        # look back more strongly at that head token.
        if pos[i - 1] in ("PUNCT", "ADP", "AUX", "VERB"):
            prev_w += 0.05

        row[0] += sink           # attention-sink behaviour (BOS)
        row[i - 1] += prev_w     # previous-token attention
        row[i] += self_w         # small self floor

        M[i] = row

    M = apply_causal_mask(M)
    M = make_row_stochastic(M)
    return tokens, M
