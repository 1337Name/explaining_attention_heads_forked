def predict_attention_map(sentence: str, tokenizer):
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    if n == 0:
        return tokens, np.zeros((0, 0))

    # Linguistic features: which model tokens are proper nouns / names
    try:
        doc = _get_nlp()(sentence)
        fwd = align_tokens_to_spacy(sentence, tokens, tokenizer)
        is_name = np.zeros(n, dtype=bool)
        for ti, sids in enumerate(fwd):
            for si in sids:
                if si < len(doc) and doc[si].pos_ == "PROPN":
                    is_name[ti] = True
    except Exception:
        is_name = np.zeros(n, dtype=bool)

    # Fallback: capitalized word-initial tokens (not the first token)
    for j, t in enumerate(tokens):
        clean = t.lstrip("\u0120")
        if j > 0 and clean[:1].isupper() and t.startswith("\u0120"):
            is_name[j] = True

    # Punctuation / function-word-like tokens that tend to query names
    relation_words = {"to", "gave", "said", "give", "decided", "went", "were", "had"}
    is_relation = np.array([t.lstrip("\u0120").lower() in relation_words for t in tokens])

    raw = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        # Attention sink on first token (sentence-initial conjunction/adverb)
        raw[i, 0] += 0.6
        # Self attention
        raw[i, i] += 0.25
        # Previous token
        if i > 0:
            raw[i, i - 1] += 0.1
        # Names receive more attention, especially from relation words / later tokens
        boost = 0.25 if (is_relation[i] or is_name[i]) else 0.1
        for j in range(i + 1):
            if is_name[j]:
                # earlier names slightly stronger (subject/indirect object pair)
                raw[i, j] += boost * (1.0 if j < n // 2 else 0.7)

    # Special case: multi-name narrative with a transfer/relation verb.
    # Observed head behaviour: strong sink on the first token, suppressed
    # self-attention, and the final query tokens look back at the names.
    # Only fires when the pattern is present; otherwise the weights above are unchanged.
    if is_name.sum() >= 2 and is_relation.any():
        for i in range(n):
            if i > 0:
                raw[i, 0] += 1.5          # strengthen sink on first token
            raw[i, i] *= 0.1              # suppress self-attention
        # Final tokens (the prompt position) retrieve the names
        for i in range(n):
            if i == n - 1 or (is_relation[i] and i >= n // 2):
                for j in range(i):
                    if is_name[j]:
                        raw[i, j] += 0.5

        # --- Refinement for the multi-name transfer pattern ---
        is_comma = np.array([t.lstrip("\u0120") == "," for t in tokens])
        # Real head: the sink dominates (~0.95) for nearly every query token.
        # Commas are less sink-heavy, so they get a smaller bonus.
        for i in range(1, n):
            raw[i, 0] += 3.0 if is_comma[i] else 6.0
        # Commas also look back at the names (real: ~0.12-0.24)
        for i in range(n):
            if is_comma[i]:
                for j in range(i):
                    if is_name[j]:
                        raw[i, j] += 0.15
        # Non-final relation words do not retrieve names (real: ~0.00-0.05)
        for i in range(n - 1):
            if is_relation[i]:
                for j in range(i):
                    if is_name[j]:
                        raw[i, j] *= 0.2

        # --- Targeted handler: transfer-verb / comma queries in the second half
        # look back at the recipient (non-subject) name, and the subject name
        # is repeated later, so the subject is the last name mention.
        # Such queries also show a weaker sink (real: ~0.4-0.6 vs ~0.9 elsewhere).
        clean_lower = [t.lstrip("\u0120").lower() for t in tokens]
        name_ids = [j for j in range(n) if is_name[j]]
        subj = name_ids[-1]
        recips = [j for j in name_ids if clean_lower[j] != clean_lower[subj]]
        if recips:
            for i in range(n // 2, n):
                if is_relation[i] or is_comma[i]:
                    raw[i, 0] *= 0.25                 # weaken sink for these queries
                    for j in recips:
                        if j < i:
                            raw[i, j] += 1.5          # recipient retrieval
                    if is_comma[i] and subj < i:
                        raw[i, subj] += 0.3           # commas also see subject

    raw = apply_causal_mask(raw)
    return tokens, make_row_stochastic(raw)
