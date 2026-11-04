"""
Minimal GPT-2 tokenizer shim. GPT2Tokenizer/GPT2TokenizerFast both come back
with vocab_size=0 / empty output under this environment's transformers
version (5.10.2 system, 4.57.6 in .venv -- different errors, same root
symptom), even though the underlying tokenizer.json in the HF cache is fine
(verified directly via the raw `tokenizers` library). data/gpt2_programs.py
only ever calls tokenizer(...).input_ids and tokenizer.convert_ids_to_tokens,
so this shim covers exactly that surface using the raw tokenizers lib.
convert_tokens_to_ids was added later: synthesised programs call it through
`embedding_similarity`, which swallows the AttributeError and returns 0.0.
"""
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer
import torch


class _Encoding:
    def __init__(self, ids, as_tensor):
        self.input_ids = torch.tensor([ids], dtype=torch.long) if as_tensor else ids

    def __getitem__(self, key):
        if key == 'input_ids':
            return self.input_ids
        raise KeyError(key)

    def keys(self):
        return ['input_ids']

    def to(self, device):
        if torch.is_tensor(self.input_ids):
            self.input_ids = self.input_ids.to(device)
        return self


class GPT2TokShim:
    def __init__(self):
        path = hf_hub_download('gpt2', 'tokenizer.json')
        self._tok = Tokenizer.from_file(path)
        self.pad_token = None
        self.eos_token = '<|endoftext|>'
        self._unk = self._tok.token_to_id('<|endoftext|>')

    def __call__(self, sentence, return_tensors=None, truncation=False, max_length=None):
        ids = self._tok.encode(sentence).ids
        if max_length is not None:
            ids = ids[:max_length]
        return _Encoding(ids, as_tensor=(return_tensors == 'pt'))

    def convert_ids_to_tokens(self, ids):
        ids = ids.tolist() if hasattr(ids, 'tolist') else list(ids)
        return [self._tok.id_to_token(i) for i in ids]

    def convert_tokens_to_ids(self, tokens):
        """The inverse of convert_ids_to_tokens, for one token or a list.

        Its absence is why `embedding_similarity` returned 0.0 for every pair:
        it calls this inside a bare `except Exception: return 0.0`, so the
        missing method looked like "these tokens are unrelated" rather than an
        error. An unknown token maps to the unk id if the vocabulary has one,
        else to the <|endoftext|> id, which is what GPT2Tokenizer does.
        """
        if isinstance(tokens, str):
            i = self._tok.token_to_id(tokens)
            return self._unk if i is None else i
        return [self.convert_tokens_to_ids(t) for t in tokens]

    def encode(self, text):
        return self._tok.encode(text).ids

    def decode(self, ids):
        ids = ids.tolist() if hasattr(ids, 'tolist') else list(ids)
        return self._tok.decode(ids)
