def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    M = np.zeros((n, n), dtype=np.float64)

    # Strip BPE space marker for comparison
    clean = [t.replace("\u0120", "").strip() for t in tokens]

    # spaCy features aligned to model tokens
    doc = spacy_parse(sentence)
    align = align_tokens_to_spacy(sentence, tokens, tokenizer)

    keys, is_content, is_name = [], [], []
    for i in range(n):
        word = doc[align[i][0]] if align[i] else None
        if word is not None:
            key = word.lemma_.lower() or clean[i].lower()
            pos = word.pos_
        else:
            key = clean[i].lower()
            pos = ""
        cap = clean[i][:1].isupper()
        keys.append(key)
        # Content words: nouns and proper nouns, or capitalized non-punctuation tokens
        is_name.append(pos == "PROPN" or (cap and pos not in ("PUNCT", "SPACE")))
        is_content.append(bool(clean[i]) and clean[i].isalnum()
                          and (pos in ("NOUN", "PROPN") or cap))

    for i in range(n):
        # Default: attention sink on the first token
        M[i, 0] = 1.0

        # Repeated content word (name or common noun): route a share of attention
        # to the token just after its most recent earlier occurrence (induction-like).
        if i > 0 and is_content[i] and keys[i]:
            prev_occ = None
            for j in range(i - 1, -1, -1):
                if keys[j] == keys[i] and is_content[j]:
                    prev_occ = j
                    break
            if prev_occ is not None and prev_occ + 1 <= i:
                # Proper names: 0.9 / 0.1 ; common nouns: slightly stronger copy share
                copy_share = 0.1 if is_name[i] else 0.15
                M[i, 0] = 1.0 - copy_share
                M[i, prev_occ + 1] += copy_share

    M = apply_causal_mask(M)
    M = make_row_stochastic(M)
    return tokens, M
