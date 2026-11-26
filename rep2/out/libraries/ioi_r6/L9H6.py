def predict_attention_map(sentence: str, tokenizer):
    tokens = tokenize(sentence, tokenizer)
    n = len(tokens)
    if n == 0:
        return tokens, np.zeros((0, 0))

    doc = spacy_parse(sentence)
    align = align_tokens_to_spacy(sentence, tokens, tokenizer)

    # Identify person/proper-noun mentions and their model-token positions.
    occ = {}        # name text -> number of spaCy occurrences
    name_tok = {}   # name text -> list of model token indices
    for w in doc:
        if w.pos_ == "PROPN" or w.ent_type_ == "PERSON":
            occ[w.text] = occ.get(w.text, 0) + 1
    for ti, sids in enumerate(align):
        for si in sids:
            w = doc[si]
            if w.text in occ:
                name_tok.setdefault(w.text, []).append(ti)

    # Subject = repeated name (first one mentioned); IO = the other name.
    subj_names = [k for k in name_tok if occ[k] >= 2]
    other_names = [k for k in name_tok if occ[k] < 2]
    subj_idx, io_idx, io_first = [], [], None
    if subj_names:
        subj_idx = name_tok[subj_names[0]]
        if other_names:
            io_idx = name_tok[other_names[0]]
    elif len(name_tok) >= 2:
        keys = list(name_tok.keys())
        subj_idx = name_tok[keys[0]]
        io_idx = name_tok[keys[1]]
    if io_idx:
        io_first = min(io_idx)

    # Special-case handler: repeated-subject IOI pattern detected.
    ioi = bool(subj_idx) and bool(io_idx) and bool(subj_names)
    second_subj = max(subj_idx) if subj_idx else -1

    # IOI-only refinements: clause-boundary punctuation between the IO mention
    # and the second subject mention, and verb cues after the second subject.
    punct_pos, cue_pos = set(), set()
    if ioi and io_first is not None:
        for ti, t in enumerate(tokens):
            s = t.lstrip("\u0120").lower()
            if s in (",", ".") and io_first < ti < second_subj:
                punct_pos.add(ti)
            if s in ("give", "gave", "to") and ti > second_subj:
                cue_pos.add(ti)

    # --- NEW: IOI-only handler for strong verb cues and connective "and" ---
    # Strong cues: "give/gave" after the second subject, plus dative "to"
    # (spaCy dep prep/dative), not infinitival "to" (aux).
    # Connective "and" between the first name and the second subject.
    ioi_cue_pos, ioi_and_pos, inf_to_pos = set(), set(), set()
    if ioi and io_first is not None:
        for ti in cue_pos:
            s = tokens[ti].lstrip("\u0120").lower()
            if s in ("give", "gave"):
                ioi_cue_pos.add(ti)
            elif s == "to":
                sids = align[ti]
                if sids and doc[sids[0]].dep_ in ("dative", "prep"):
                    ioi_cue_pos.add(ti)
                elif sids and doc[sids[0]].dep_ == "aux":
                    # NEW: infinitival "to" ("decided to give") is not a dative cue
                    inf_to_pos.add(ti)
        for ti, t in enumerate(tokens):
            s = t.lstrip("\u0120").lower()
            if s == "and" and io_first < ti < second_subj:
                ioi_and_pos.add(ti)
    # --- END NEW ---

    M = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        if ioi:
            if i == n - 1:
                # Final prediction position: sink is largely abandoned in
                # favour of the indirect-object name (handled below).
                sink_w, self_w, subj_w = 0.20, 0.15, 0.02
            else:
                # Non-final positions: head sinks very strongly onto the
                # first token, with little self or subject attention.
                sink_w, self_w, subj_w = 0.95, 0.02, 0.02
        else:
            sink_w, self_w, subj_w = 0.40, 0.15, 0.08

        # --- NEW: reduce sink at IOI verb cues and clause-boundary punctuation
        if ioi and i in ioi_cue_pos:
            sink_w = 0.35
        if ioi and i in punct_pos:
            sink_w = 0.75
        # --- END NEW

        # Attention-sink component on the first token.
        M[i, 0] += sink_w
        # Self-attention component.
        M[i, i] += self_w
        # Weak previous-token component.
        if i >= 1:
            M[i, i - 1] += 0.05
        # Subject name is attended lightly.
        for j in subj_idx:
            if j <= i:
                M[i, j] += subj_w
        # Indirect-object name.
        if io_first is not None and i > io_first:
            if ioi:
                # IO pull: strong at the final position, moderate at verb cues
                # after the second subject, none at other mid-clause positions.
                if i == n - 1:
                    io_w = 1.0
                elif i > second_subj:
                    io_w = 0.6 if i in cue_pos else 0.0
                else:
                    io_w = 0.0
                # NEW: infinitival "to" does not pull toward the IO name
                if i in inf_to_pos:
                    io_w = 0.0
                for j in io_idx:
                    if j <= i:
                        M[i, j] += io_w
            else:
                for j in io_idx:
                    if j <= i:
                        M[i, j] += 0.30

        # --- NEW: extra IO pull at strong verb cues, and at "and" after first name
        if ioi and i in ioi_cue_pos:
            # Dative cue: moderate (reduced) IO pull, plus a share of
            # attention to the repeated subject name, which the head
            # also tracks at these positions.
            for j in io_idx:
                if j <= i:
                    M[i, j] += 0.3
            for j in subj_idx:
                if j <= i:
                    M[i, j] += 0.3
        if ioi and i in ioi_and_pos:
            for j in io_idx:
                if j <= i:
                    M[i, j] += 0.15
        # --- END NEW

        # IOI special case: clause-boundary punctuation binds to the IO name
        # and to the first subject mention.
        if ioi and i in punct_pos:
            for j in io_idx:
                if j <= i:
                    M[i, j] += 0.40
            for j in subj_idx:
                if j < second_subj and j <= i:
                    M[i, j] += 0.25

    M = apply_causal_mask(M)
    M = make_row_stochastic(M)
    return tokens, M
