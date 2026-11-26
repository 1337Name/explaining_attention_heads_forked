def predict_attention_map(sentence: str, tokenizer) -> tuple[list[str], np.ndarray]:
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    M = np.zeros((n, n), dtype=np.float64)

    for i in range(n):
        # Self-attention is a consistent low-mid component.
        M[i, i] += 0.15

        # The first token acts as an attention sink for most positions.
        if i > 0:
            M[i, 0] += 0.6

        # Weak attention to the immediately preceding token.
        if i > 0:
            M[i, i - 1] += 0.03

        # Repeated names/content words: attend to the earliest prior
        # occurrence of the same token (copy/induction-like behavior).
        # Capitalized names are weighted most strongly.
        prev = [j for j in range(1, i) if tokens[j] == tokens[i]]
        if prev:
            is_name = tokens[i].startswith("\u0120") and tokens[i][1:2].isupper()
            w = 0.6 if is_name else 0.3
            M[i, prev[0]] += w
            # Duplicate names shift some mass away from the sink.
            M[i, 0] *= 0.5

    # --- Special case: sentences with a repeated capitalized name
    # (IOI-style). Here the head is almost pure sink, self-attention
    # is near zero, repeated function/content words are ignored, and
    # repeated names copy strongly from their first occurrence.
    def _is_name(t):
        return t.startswith("\u0120") and t[1:2].isupper()

    # Function words that should not trigger copying.
    _FUNC = {
        "the", "a", "an", "and", "or", "but", "to", "of", "in", "on", "at",
        "for", "with", "by", "from", "as", "is", "was", "were", "be", "been",
        "it", "its", "he", "she", "they", "them", "his", "her", "their",
        "i", "you", "we", "me", "us", "my", "your", "our", "that", "this",
        "these", "those", "what", "which", "who", "when", "while", "if",
        "then", "so", "not", "had", "has", "have", "did", "do", "does",
    }

    ioi = False
    for i in range(1, n):
        if _is_name(tokens[i]) and any(tokens[j] == tokens[i] for j in range(1, i)):
            ioi = True
            break

    if ioi:
        for i in range(1, n):
            # Content tokens (names, nouns, verbs) keep moderate self-attention;
            # function words and punctuation are suppressed as before.
            word_i = tokens[i].lstrip("\u0120").lower()
            is_content = _is_name(tokens[i]) or (word_i.isalpha() and word_i not in _FUNC)
            if is_content:
                M[i, i] = 0.1       # observed ~0.06-0.13 self-attention on content tokens
            else:
                M[i, i] *= 0.1      # self-attention largely absent
            M[i, 0] += 0.5          # strengthen attention sink
            for j in range(1, i):
                if tokens[j] == tokens[i]:
                    first = next(k for k in range(1, i) if tokens[k] == tokens[i])
                    if _is_name(tokens[i]):
                        if j == first:
                            # Repeated name (IO/S duplicate) copies strongly
                            # from its first occurrence.
                            M[i, j] = max(M[i, j], 1.5)
                    else:
                        word = tokens[i].lstrip("\u0120").lower()
                        if word.isalpha() and word not in _FUNC:
                            # Repeated content noun (e.g. "ring", "snack"):
                            # partially copy the earliest mention, and shift
                            # some mass away from the sink.
                            if j == first:
                                M[i, j] = max(M[i, j], 0.5)
                                M[i, 0] *= 0.5
                            else:
                                M[i, j] = 0.0
                        else:
                            M[i, j] = 0.0  # no copying of repeated function words

        # --- Refinement for IOI sentences (only active when ioi is True) ---
        # Repeated names copy from their first mention instead of the sink;
        # all other rows are pushed more firmly onto the sink.
        for i in range(1, n):
            prior_first = [j for j in range(1, i) if tokens[j] == tokens[i]]
            if prior_first and _is_name(tokens[i]):
                # Repeated name: suppress sink, strong copy from first mention
                M[i, 0] *= 0.25
                M[i, prior_first[0]] = max(M[i, prior_first[0]], 1.2)
            else:
                # Generic rows: damp non-sink off-diagonal weights, boost sink
                for j in range(1, i):
                    M[i, j] *= 0.3
                M[i, 0] += 0.5

        # --- Added special case: repeated content nouns in IOI sentences ---
        # Repeated content nouns (e.g. "ring", "snack") in the second clause
        # copy their first mention much more strongly than the generic
        # refinement allows, and pull mass off the sink. Names, function
        # words, and sentences without an IOI pattern are untouched.
        for i in range(1, n):
            prior = [j for j in range(1, i) if tokens[j] == tokens[i]]
            if not prior or _is_name(tokens[i]):
                continue
            word = tokens[i].lstrip("\u0120").lower()
            if word.isalpha() and word not in _FUNC:
                M[i, prior[0]] = max(M[i, prior[0]], 1.2)
                M[i, 0] *= 0.25

    M = apply_causal_mask(M)
    M = make_row_stochastic(M)
    return tokens, M
