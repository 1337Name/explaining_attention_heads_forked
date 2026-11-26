def predict_attention_map(sentence: str, tokenizer):
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    clean = [t.replace("\u2581", "").strip() for t in tokens]
    fwd = align_tokens_to_spacy(sentence, tokens, tokenizer)
    doc = spacy_parse(sentence)

    # Coarse POS per model token (from first overlapping spaCy token)
    pos = []
    for t in range(n):
        if fwd[t]:
            pos.append(doc[fwd[t][0]].pos_)
        else:
            pos.append("")

    def is_punct(c):
        return not c or not any(ch.isalnum() for ch in c)

    def is_noun_like(k):
        return pos[k] in ("NOUN", "PROPN") and not is_punct(clean[k])

    def is_short_entity(c):
        # Short capitalized alphabetic identifier
        return c.isalpha() and len(c) <= 2 and c[0].isupper()

    def is_repeated_entity(k):
        # A short identifier that already occurred earlier in the sentence
        return is_short_entity(clean[k]) and any(
            clean[j] == clean[k] for j in range(1, k))

    # Mass budget per row (renormalized afterwards)
    SINK_DEFAULT = 0.80   # attention sink for content / determiner tokens
    SINK_PRED = 0.65      # verbs, auxiliaries, prepositions keep more mass local
    SINK_PUNCT = 0.60     # punctuation spreads more mass to context
    PREV = 0.05           # local attention to previous token
    PREV_PUNCT = 0.10     # punctuation also looks at previous token
    SUBJ = 0.12           # clause-subject component (content tokens)
    NOUN_PREV = 0.12      # predicates look back at nearest noun in clause
    PUNCT_NOUN = 0.05     # punctuation looks at nearest preceding noun
    ENT = 0.35            # retrieval of a repeated short identifier

    PRED_POS = ("VERB", "AUX", "ADP", "ADV", "PART", "CCONJ", "SCONJ")

    M = np.zeros((n, n), dtype=np.float64)
    M[0, 0] = 1.0

    for i in range(1, n):
        row = M[i]
        punct = is_punct(clean[i])
        p = pos[i]

        if punct:
            sink, prev = SINK_PUNCT, PREV_PUNCT
        elif p in PRED_POS:
            sink, prev = SINK_PRED, PREV
        else:
            sink, prev = SINK_DEFAULT, PREV

        row[0] += sink
        row[i - 1] += prev

        # Start of the current clause: token after the last ',' or '.' before i
        cs = -1
        for k in range(i - 1, -1, -1):
            if clean[k] in (",", "."):
                cs = k
                break
        clause_start = cs + 1

        # Clause subject: first noun-like token in the current clause
        subj = None
        for k in range(max(clause_start, 1), i):
            if is_noun_like(k):
                subj = k
                break
        if subj is not None and not punct:
            row[subj] += SUBJ

        # Nearest preceding noun inside the current clause (for predicates)
        if not punct and p in PRED_POS:
            for k in range(i - 1, max(clause_start, 1) - 1, -1):
                if is_noun_like(k):
                    row[k] += NOUN_PREV
                    break

        # Punctuation looks back at the nearest preceding noun in the sentence
        if punct:
            for k in range(i - 1, 0, -1):
                if is_noun_like(k):
                    row[k] += PUNCT_NOUN
                    break

        # Retrieval of a repeated short identifier among the last two tokens
        for k in (i - 1, i - 2):
            if k >= 1 and is_repeated_entity(k):
                row[k] += ENT
                break

    M = apply_causal_mask(M)
    return tokens, make_row_stochastic(M)
