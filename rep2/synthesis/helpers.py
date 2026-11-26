"""copied from paper (code/lib/program_synthesis.py), except: the space marker in _char_spans comes from the
model registry"""

from ..models.registry import REGISTRY

HELPERS_TEMPLATE = '''\
import numpy as np

_MODEL_ID = {model_id!r}
_nlp = None
_emb = None


def _get_nlp():
    global _nlp
    if _nlp is None:
        import spacy
        _nlp = spacy.load("en_core_web_sm")
    return _nlp


def _get_embeddings():
    """Input-embedding matrix of the model under study, loaded once."""
    global _emb
    if _emb is None:
        from transformers import AutoModel
        m = AutoModel.from_pretrained(_MODEL_ID)
        _emb = m.get_input_embeddings().weight.detach().to("cpu").float().numpy()
    return _emb


def tokenize(sentence, tokenizer):
    """Model tokens for `sentence`, as strings. This is the tokenization every
    program must use -- the attention matrix is aligned to it."""
    ids = tokenizer(sentence, return_tensors="pt").input_ids[0]
    return tokenizer.convert_ids_to_tokens(ids)


def spacy_parse(sentence):
    """spaCy Doc: .pos_, .dep_, .head, .ent_type_, .lemma_ ..."""
    return _get_nlp()(sentence)


def _char_spans(sentence, tokenizer):
    """(start, end) char span per model token. Uses fast-tokenizer offsets when
    available, else falls back to cumulative decoded length."""
    try:
        enc = tokenizer(sentence, return_offsets_mapping=True)
        om = enc["offset_mapping"]
        if om and any(e > s for s, e in om):
            return [tuple(x) for x in om]
    except Exception:
        pass
    spans, pos = [], 0
    for t in tokenize(sentence, tokenizer):
        clean = t.lstrip("{space_marker}").lstrip("##").lstrip()
        idx = sentence.find(clean, pos) if clean else pos
        if idx < 0:
            idx = pos
        spans.append((idx, idx + len(clean)))
        pos = idx + max(len(clean), 1)
    return spans


def align_tokens_to_spacy(sentence, tokens, tokenizer):
    """For each model token, the indices of spaCy tokens it overlaps."""
    doc = _get_nlp()(sentence)
    spans = _char_spans(sentence, tokenizer)
    out = []
    for (s, e) in spans[:len(tokens)]:
        out.append([k for k, w in enumerate(doc)
                    if not (w.idx + len(w.text) <= s or w.idx >= e)])
    while len(out) < len(tokens):
        out.append([])
    return out


def align_spacy_to_tokens(sentence, tokens, tokenizer):
    """Inverse map: for each spaCy token, the model-token indices covering it."""
    doc = _get_nlp()(sentence)
    fwd = align_tokens_to_spacy(sentence, tokens, tokenizer)
    out = [[] for _ in doc]
    for ti, sids in enumerate(fwd):
        for si in sids:
            if si < len(out):
                out[si].append(ti)
    return out


def get_modifying_adjectives(token):
    """spaCy children of `token` that are adjectival modifiers."""
    return [c for c in token.children if c.dep_ in ("amod", "advmod")]


def embedding_similarity(tokens, i, j, tokenizer):
    """Cosine similarity between tokens[i] and tokens[j] in the model's own
    input-embedding space. Use this instead of string equality to catch
    morphological and semantic relatives ("heard"/"hear", "cat"/"kitten")."""
    emb = _get_embeddings()
    try:
        a = emb[tokenizer.convert_tokens_to_ids(tokens[i])]
        b = emb[tokenizer.convert_tokens_to_ids(tokens[j])]
    except Exception:
        return 0.0
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def make_row_stochastic(matrix):
    """Normalize each row to sum to 1; uniform-causal fallback for dead rows."""
    m = np.asarray(matrix, dtype=np.float64).copy()
    m[m < 0] = 0.0
    for i in range(m.shape[0]):
        s = m[i].sum()
        if s <= 0:
            m[i, : i + 1] = 1.0 / (i + 1)
        else:
            m[i] /= s
    return m


def apply_causal_mask(matrix):
    """Zero the strict upper triangle: token i may only attend to j <= i."""
    return np.tril(np.asarray(matrix, dtype=np.float64))
'''


def helpers_source(model_id: str) -> str:
    # space marker from the registry, written as an escape (\u0120 for GPT-2) like the original text
    marker = REGISTRY[model_id].space_marker.encode("unicode_escape").decode()
    return HELPERS_TEMPLATE.format(model_id=model_id, space_marker=marker)
