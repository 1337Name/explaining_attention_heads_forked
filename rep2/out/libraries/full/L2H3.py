def predict_attention_map(sentence: str, tokenizer):
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    if n == 0:
        return tokens, np.zeros((0, 0))

    doc = spacy_parse(sentence)
    fwd = align_tokens_to_spacy(sentence, tokens, tokenizer)

    # Per model token: spaCy POS and dependency label (if aligned)
    pos, dep, clean = [], [], []
    for ti, sids in enumerate(fwd):
        if sids:
            w = doc[sids[0]]
            pos.append(w.pos_)
            dep.append(w.dep_)
        else:
            pos.append("X")
            dep.append("")
        clean.append(tokens[ti].lstrip("\u0120").lower())

    determiners = {"the", "a", "an", "his", "her", "their", "every",
                   "this", "that", "my", "your", "its", "our", "one"}
    is_det = [(clean[k] in determiners) or pos[k] == "DET"
              or dep[k] == "poss" for k in range(n)]
    is_head_pos = [pos[k] in ("NOUN", "PROPN", "ADJ", "NUM") for k in range(n)]

    # Sentence-start index for each token
    boundary = {".", "!", "?", "\u010a", "\u010a\u010a", '."', '!"', '?"'}
    sent_start = [0] * n
    cur = 0
    for i in range(n):
        sent_start[i] = cur
        if tokens[i] in boundary or tokens[i].endswith("\u010a"):
            cur = i + 1

    # Special-case handler: local within-clause attention.
    # Observed in the real head: mass goes to the 1-2 preceding tokens inside
    # the current sentence, and the first-token sink is much weaker than the
    # original code assumes. Applied only to positions inside a sentence
    # (not the sentence-initial token) and only to the local offsets.
    LOCAL_SINK_SCALE = 0.4      # multiplies the first-token sink for these rows
    LOCAL_D1_BONUS = 2.0        # extra weight on token i-1 (same sentence)
    LOCAL_D2_BONUS = 0.8        # extra weight on token i-2 (same sentence)

    M = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        in_sentence = sent_start[i] < i  # not the first token of its sentence
        for j in range(i + 1):
            w = 0.05 * np.exp(-(i - j) / 6.0)   # weak recency background
            if j == 0:
                sink = 2.5
                if in_sentence and sent_start[i] > 0:
                    sink *= LOCAL_SINK_SCALE
                w += sink                          # first-token sink
            if j == i:
                w += 0.3                          # self attention
            if j == i - 1 and is_det[j] and is_head_pos[i]:
                w += 4.0                          # determiner -> noun/adj head

            # Local within-sentence handler
            if j < i and j >= sent_start[i] and j != 0:
                d = i - j
                if d == 1:
                    w += LOCAL_D1_BONUS
                elif d == 2:
                    w += LOCAL_D2_BONUS

            s = sent_start[i]
            if j == s and s > 0 and j != i:
                w += 1.5                          # attend to sentence-initial word
            M[i, j] = w

    M = apply_causal_mask(M)
    M = make_row_stochastic(M)
    return list(tokens), M
