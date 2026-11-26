def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    if n == 0:
        return tokens, np.zeros((0, 0))

    doc = spacy_parse(sentence)
    aligned = align_tokens_to_spacy(sentence, tokens, tokenizer)

    pos = []
    for sids in aligned:
        pos.append(doc[sids[0]].pos_ if sids else "X")

    # Clean token text (strip GPT-2 space marker)
    clean = [t.replace("\u0120", "").strip() for t in tokens]

    is_name = [False] * n
    is_punct = [False] * n
    is_verb_prep = [False] * n
    for i in range(n):
        c = clean[i]
        if pos[i] == "PROPN" or (c[:1].isupper() and pos[i] not in ("PUNCT",)
                                 and c.isalpha() and i > 0):
            is_name[i] = True
        if c and all(ch in ".,;:!?" for ch in c):
            is_punct[i] = True
        if pos[i] in ("VERB", "ADP", "PART"):
            is_verb_prep[i] = True

    # --- Special-case handler: IOI-style sentences (>=2 names, one repeated) ---
    name_texts = [clean[i] for i in range(n) if is_name[i]]
    distinct_names = set(name_texts)
    ioi_mode = (len(distinct_names) >= 2 and
                any(name_texts.count(x) >= 2 for x in distinct_names))

    # Extra IOI bookkeeping (only used when ioi_mode is True)
    first_name = [False] * n     # first mention of a name
    copy_noun = [False] * n      # repeated content noun -> induction copy
    if ioi_mode:
        seen_names = set()
        for i in range(n):
            if is_name[i]:
                if clean[i] not in seen_names:
                    first_name[i] = True
                seen_names.add(clean[i])
            if (pos[i] == "NOUN" and clean[i]
                    and any(clean[j] == clean[i] for j in range(i))):
                copy_noun[i] = True

    S = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        # Attention sink on the first token
        S[i, 0] += 2.0
        # Self-attention (suppressed for non-initial rows in IOI mode)
        if not (ioi_mode and i > 0):
            S[i, i] += 1.0
        # Weak previous-token component
        if i > 0:
            S[i, i - 1] += 0.2

        # IOI mode: function words/punctuation sink strongly to token 0
        # (repeated nouns copy instead, and first-mention names also sink)
        if ioi_mode and i > 0 and not is_name[i] and not copy_noun[i]:
            S[i, 0] += 4.0
        # IOI mode: first-mention names also sink strongly to token 0
        if ioi_mode and i > 0 and first_name[i]:
            S[i, 0] += 4.0

        # Names attend to earlier names (IOI-style name tracking)
        # In IOI mode, only repeated (non-first-mention) names do this.
        if is_name[i] and not (ioi_mode and first_name[i]):
            for j in range(i):
                if is_name[j]:
                    S[i, j] += 1.5

        # Punctuation attends to earlier names and the first token
        if is_punct[i]:
            for j in range(i):
                if is_name[j]:
                    S[i, j] += 0.5

        # Late verbs/prepositions strongly favor the sink
        if is_verb_prep[i] and i > n / 2:
            S[i, 0] += 2.0

        # Induction-style copying
        if clean[i] and not is_punct[i]:
            if ioi_mode:
                # Names and repeated nouns copy; other function words don't
                if is_name[i] or copy_noun[i]:
                    for j in range(1, i + 1):
                        if clean[j - 1] == clean[i]:
                            S[i, j] += 12.0
            else:
                for j in range(1, i + 1):
                    if clean[j - 1] == clean[i]:
                        S[i, j] += 6.0

    S = apply_causal_mask(S)
    S = make_row_stochastic(S)
    return tokens, S
