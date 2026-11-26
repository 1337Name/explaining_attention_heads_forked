def predict_attention_map(sentence: str, tokenizer):
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    norm = [t.replace("\u2581", "").lower() for t in tokens]
    raw = [t.replace("\u2581", "") for t in tokens]

    # Part-of-speech gate for each model token (via spaCy alignment).
    doc = spacy_parse(sentence)
    aligned = align_tokens_to_spacy(sentence, tokens, tokenizer)
    is_content = []
    for sids in aligned:
        is_content.append(any(doc[k].pos_ in ("PROPN", "NOUN")
                              for k in sids if k < len(doc)))

    # Shape cue: a capitalized alphabetic piece inside the sentence behaves
    # like a name/label, even when spaCy tags it inconsistently.
    def name_like(k):
        w = raw[k]
        return k > 0 and w[:1].isupper() and w.isalpha()

    M = np.zeros((n, n), dtype=np.float64)

    for i in range(n):
        if i == 0:
            M[0, 0] = 1.0
            continue

        # Most recent earlier occurrence of the same surface token.
        prev_matches = [j for j in range(i - 1, -1, -1)
                        if norm[j] == norm[i] and norm[j] != ""]

        eligible = is_content[i] or name_like(i)

        if prev_matches and eligible:
            # Induction on repeated labels: copy what followed the earlier
            # occurrence, with a strong attention-sink share kept.
            j = prev_matches[0]
            M[i, 0] += 0.50              # attention sink
            M[i, j + 1] += 0.36          # token that followed the earlier occurrence
            M[i, j] += 0.04              # small direct weight on the earlier occurrence
            M[i, : i + 1] += 0.10 / (i + 1)
        else:
            # Default: attention sink dominates; no spurious previous-token spike.
            M[i, 0] += 0.88
            M[i, i - 1] += 0.04
            M[i, : i + 1] += 0.08 / (i + 1)

    M = apply_causal_mask(M)
    return tokens, make_row_stochastic(M)
