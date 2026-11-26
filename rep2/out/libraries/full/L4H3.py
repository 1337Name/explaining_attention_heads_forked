def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    if n == 0:
        return tokens, np.zeros((0, 0))

    doc = spacy_parse(sentence)
    aligned = align_tokens_to_spacy(sentence, tokens, tokenizer)

    # Part-of-speech tag per model token (first overlapping spaCy token)
    pos = []
    lemmas = []
    deps = []  # NEW: dependency label per model token
    for sids in aligned:
        if sids:
            w = doc[sids[0]]
            pos.append(w.pos_)
            lemmas.append(w.lemma_.lower())
            deps.append(w.dep_)
        else:
            pos.append("X")
            lemmas.append(tokens[len(lemmas)].lstrip("\u0120").lower())
            deps.append("")

    noun_like = {"NOUN", "PROPN"}
    predicate_like = {"VERB", "AUX", "ADJ", "ADV", "PRON"}
    function_like = {"DET", "ADP", "PUNCT", "CCONJ", "PART"}

    # NEW: the "time" in the opening "Once upon a time" idiom is not a head noun
    idiom_time = set(j for j in range(min(n, 6))
                     if lemmas[j] == "time" and j > 0)

    scores = np.zeros((n, n), dtype=np.float64)

    for i in range(n):
        # Attention sink on the first token
        sink = 0.25
        if tokens[i].lstrip("\u0120").lower() in ("day", "suddenly", "once"):
            sink = 0.6
        scores[i, 0] += sink

        # Self and previous-token attention
        scores[i, i] += 0.15
        if i > 0:
            scores[i, i - 1] += 0.05

        # Most recent noun before position i (subject/head candidate)
        last_noun = None
        for j in range(i - 1, -1, -1):
            if pos[j] in noun_like and j not in idiom_time:  # NEW: idiom guard
                last_noun = j
                break

        # Predicates, modifiers, pronouns -> most recent noun
        if pos[i] in predicate_like and last_noun is not None:
            scores[i, last_noun] += 0.5

        # NEW: verbs/auxiliaries -> nearest preceding clause subject
        if pos[i] in {"VERB", "AUX"}:
            subj = None
            for j in range(i - 1, -1, -1):
                if deps[j] in ("nsubj", "nsubjpass"):
                    subj = j
                    break
            if subj is not None:
                scores[i, subj] += 0.4

        # Nouns -> earlier noun with same lemma (coreference), else previous noun
        if pos[i] in noun_like:
            same = None
            for j in range(i - 1, -1, -1):
                if pos[j] in noun_like and lemmas[j] == lemmas[i]:
                    same = j
                    break
            if same is not None:
                scores[i, same] += 0.4
            elif last_noun is not None:
                scores[i, last_noun] += 0.2

        # Function words -> nearest preceding noun, weakly
        if pos[i] in function_like and last_noun is not None:
            scores[i, last_noun] += 0.2

        # Small embedding-similarity bonus toward earlier tokens
        for j in range(max(0, i - 8), i):
            sim = embedding_similarity(tokens, i, j, tokenizer)
            if sim > 0.5:
                scores[i, j] += 0.1 * sim

    scores = apply_causal_mask(scores)
    matrix = make_row_stochastic(scores)
    return tokens, matrix
