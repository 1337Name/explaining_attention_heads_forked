def predict_attention_map(sentence: str, tokenizer):
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    doc = spacy_parse(sentence)
    align = align_tokens_to_spacy(sentence, tokens, tokenizer)

    # Part-of-speech per model token (from the spaCy token it overlaps)
    pos = []
    for sids in align:
        pos.append(doc[sids[0]].pos_ if sids else "X")
    is_name = [p == "PROPN" for p in pos]
    norm = [t.lower() for t in tokens]

    M = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        if i == 0:
            M[0, 0] = 1.0
            continue

        prev_names = [j for j in range(1, i) if is_name[j]]
        # A repeated entity: an earlier entity with the same surface form
        is_repeat = is_name[i] and any(norm[j] == norm[i] for j in prev_names)

        # Sink on the first token. Ordinary tokens (most of the sequence) send
        # the bulk of their mass to the first token, with a small residual.
        if is_name[i] and not is_repeat:
            sink = 0.90
            name_share = 0.20 if prev_names else 0.0
        elif is_repeat:
            sink = 0.40
            name_share = 0.50
        else:
            sink = 0.88
            name_share = 0.0
        M[i, 0] += sink
        remaining = 1.0 - sink

        # Repeated entities look back at earlier entities, weighted by identity
        # and embedding similarity
        if name_share > 0 and prev_names:
            scores = {}
            for j in prev_names:
                same = 1.0 if norm[j] == norm[i] else 0.0
                sim = embedding_similarity(tokens, i, j, tokenizer)
                scores[j] = 1.0 + 2.0 * same + max(sim, 0.0)
            tot = sum(scores.values())
            for j, s in scores.items():
                M[i, j] += remaining * name_share * s / tot
        rest = remaining * (1.0 - name_share)

        # Residual mass: mostly the immediately preceding token (local context),
        # the rest spread over earlier content words with recency decay
        if rest > 0:
            if i == 1:
                M[i, 0] += rest
            else:
                M[i, i - 1] += 0.5 * rest
                weights = np.zeros(i)
                for j in range(1, i):
                    w = 0.2
                    if pos[j] in ("NOUN", "VERB", "PROPN"):
                        w += 0.5
                    weights[j] = w * (0.97 ** (i - j))
                weights[1:i] = weights[1:i] / weights[1:i].sum()
                M[i, 1:i] += 0.5 * rest * weights[1:i]

    M = apply_causal_mask(M)
    return tokens, make_row_stochastic(M)
