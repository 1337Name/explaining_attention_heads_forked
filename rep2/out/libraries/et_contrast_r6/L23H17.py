def predict_attention_map(sentence: str, tokenizer):
    import string
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    if n == 0:
        return tokens, np.zeros((0, 0))

    # Surface shape of each model token (no SentencePiece marker)
    def _core(t):
        return t.replace("\u2581", "").replace("<", "").replace(">", "")

    core = [_core(t) for t in tokens]
    is_punct_tok = np.zeros(n, dtype=bool)
    is_sent_end = np.zeros(n, dtype=bool)
    for i, c in enumerate(core):
        if c and all(ch in string.punctuation for ch in c):
            is_punct_tok[i] = True
            if any(ch in ".!?" for ch in c):
                is_sent_end[i] = True

    # Linguistic features per model token via spaCy alignment
    doc = _get_nlp()(sentence)
    align = align_tokens_to_spacy(sentence, tokens, tokenizer)
    is_noun = np.zeros(n, dtype=bool)
    is_subj = np.zeros(n, dtype=bool)
    is_det = np.zeros(n, dtype=bool)
    is_punct = is_punct_tok.copy()
    for i, sids in enumerate(align):
        for s in sids:
            w = doc[s]
            if w.pos_ in ("NOUN", "PROPN"):
                is_noun[i] = True
            if w.dep_ in ("nsubj", "nsubjpass"):
                is_subj[i] = True
            if w.is_punct:
                is_punct[i] = True
            if w.pos_ == "DET":
                is_det[i] = True
    is_delim = is_punct | is_det

    # Position of the last sentence boundary before the final token
    last_end = -1
    for i in range(n - 1):
        if is_sent_end[i]:
            last_end = i

    M = np.zeros((n, n), dtype=np.float64)
    M[0, 0] = 1.0
    for i in range(1, n):
        last = (i == n - 1)
        in_tail = i > last_end

        # Attention-sink mass: near-total for sentence-initial positions and
        # ordinary content tokens; reduced on delimiters, sentence ends,
        # and on the final query segment.
        if i <= 4 and not last:
            bos = 0.97
        elif last:
            bos = 0.5
        elif is_sent_end[i]:
            bos = 0.6
        elif is_delim[i]:
            bos = 0.78
        elif in_tail:
            bos = 0.75
        else:
            bos = 0.93
        M[i, 0] = bos
        rest = 1.0 - bos

        # Sentence-final punctuation keeps some mass on itself
        if is_sent_end[i]:
            M[i, i] += 0.2 * rest
            rest *= 0.8

        cand = {}
        for j in range(1, i):
            score = 0.0
            # Nouns (subjects weighted more) act as content sources
            if is_noun[j]:
                score += 1.0 + (0.5 if is_subj[j] else 0.0)
            # Repetition of identical or similar tokens
            if tokens[i] == tokens[j]:
                score += 1.0
            elif embedding_similarity(tokens, i, j, tokenizer) > 0.6:
                score += 0.3
            # Delimiters attend to earlier delimiters of the same kind
            if is_delim[i] and is_delim[j]:
                score += 0.5 if is_punct[i] == is_punct[j] else 0.2
            # Delimiters look back at the early sentence start
            if is_delim[i] and j == 1:
                score += 0.3
            if score > 0:
                score *= 1.0 / (1.0 + 0.05 * (i - j))
                cand[j] = score

        if last:
            for j in list(cand):
                if is_noun[j]:
                    cand[j] *= 2.0

        total = sum(cand.values())
        if total > 0:
            for j, v in cand.items():
                M[i, j] += rest * v / total
        else:
            M[i, 1:i + 1] += rest / i

    M = apply_causal_mask(M)
    M = make_row_stochastic(M)
    return tokens, M
