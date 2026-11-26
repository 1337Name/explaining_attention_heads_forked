def predict_attention_map(sentence: str, tokenizer):
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    M = np.zeros((n, n), dtype=np.float64)

    norm = [t.replace("\u2581", "").lower() for t in tokens]
    surface = [t.replace("\u2581", "") for t in tokens]

    # Part-of-speech per model token (via spaCy alignment)
    doc = spacy_parse(sentence)
    aligned = align_tokens_to_spacy(sentence, tokens, tokenizer)
    pos = []
    for sids in aligned:
        pos.append(doc[sids[0]].pos_ if sids else "X")

    content_pos = {"NOUN", "PROPN", "VERB", "ADJ", "NUM", "ADV"}
    is_content = [p in content_pos for p in pos]
    is_punct = [(nt == "" or not any(c.isalnum() for c in nt)) for nt in norm]
    is_func = [(not is_content[i]) and (not is_punct[i]) for i in range(n)]
    capitalized = [(s[:1].isupper()) for s in surface]

    for i in range(n):
        if i == 0:
            M[0, 0] = 1.0
            continue

        row = np.zeros(i + 1)
        same = [j for j in range(1, i) if norm[i] != "" and norm[j] == norm[i]]
        repeated = len(same) > 0
        # A function word that opens a new clause (directly after punctuation)
        clause_start = is_punct[i - 1] and is_func[i]

        # Mass profile per token type:
        #   bos   : attention sink on the first token
        #   rep   : mass spread over earlier identical tokens
        #   prev  : previous-token attention
        #   self_ : self attention
        #   first : attention to the first real word
        #   uni   : diffuse attention over all visible tokens
        if is_punct[i]:
            bos, rep, prev, self_, first, uni = 0.60, (0.10 if repeated else 0.0), 0.05, 0.05, 0.04, 0.03
        elif is_content[i]:
            # Content words sink almost entirely into BOS, capitalized ones most of all
            bos = 0.88 if capitalized[i] else 0.80
            rep = 0.04 if repeated else 0.0
            prev, self_, first, uni = 0.04, 0.03, 0.05, 0.03
        else:
            if clause_start:
                bos = 0.36
                prev = 0.10 + 0.12  # clause-initial word looks back at the punctuation
                self_ = 0.12
                first = 0.04
            else:
                bos = 0.45 if repeated else 0.55
                prev = 0.10
                self_ = 0.07
                first = 0.05
            # Function words right after a verb look back at it strongly
            if pos[i - 1] == "VERB":
                prev += 0.40
            rep = 0.12 if repeated else 0.0
            uni = 0.03

        row[0] += bos
        row[i - 1] += prev
        row[i] += self_
        row[1] += first
        row[: i + 1] += uni / (i + 1)

        if repeated and rep > 0:
            for j in same:
                row[j] += rep / len(same)

        M[i, : i + 1] = row

    M = apply_causal_mask(M)
    return tokens, make_row_stochastic(M)
