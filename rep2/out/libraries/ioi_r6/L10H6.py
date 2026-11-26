def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    doc = spacy_parse(sentence)
    align = align_tokens_to_spacy(sentence, tokens, tokenizer)

    # Part-of-speech tag per model token (from the first overlapping spaCy token)
    pos = [doc[sids[0]].pos_ if sids else "X" for sids in align]
    is_name = [p == "PROPN" for p in pos]
    is_noun = [p in ("NOUN", "PROPN") for p in pos]

    # First proper noun = the subject name that later tokens route to
    first_name = next((j for j in range(n) if is_name[j]), None)

    # Start of the second clause (token after the first comma)
    comma = next((j for j, t in enumerate(tokens)
                  if t.replace("\u0120", "") == ","), None)
    second_start = comma + 1 if comma is not None else n

    M = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        # Attention sink on the first token and self-attention
        M[i, 0] += 3.0
        M[i, i] += 2.0

        # Weak previous-token bias
        if i - 1 >= 0:
            M[i, i - 1] += 0.5

        # Diffuse background over the causal prefix
        M[i, : i + 1] += 0.05

        # Names attract attention from every query, weakly
        for j in range(i + 1):
            if is_name[j]:
                M[i, j] += 0.6

        # Second-clause tokens route to the subject name
        if first_name is not None and i >= second_start:
            M[i, first_name] += 1.5

        # Function words and clause tokens link to earlier nouns
        if pos[i] in ("ADP", "PART", "DET", "PUNCT", "VERB", "PRON", "AUX"):
            for j in range(i):
                if is_noun[j] and not is_name[j]:
                    M[i, j] += 1.0

    # Special case: sentence opens with a subordinating/adverbial clause word
    # ("While", "When", "Then", ...). The head then routes almost all attention
    # to that first token and suppresses self-attention.
    first_tok = tokens[0].replace("\u0120", "").lower() if n > 0 else ""
    opener_words = ("while", "when", "then", "after", "before", "as", "once")
    if n > 2 and (pos[0] in ("SCONJ", "ADV", "CCONJ") or first_tok in opener_words):
        for i in range(1, n):
            M[i, 0] += 30.0

    M = apply_causal_mask(M)
    return tokens, make_row_stochastic(M)
