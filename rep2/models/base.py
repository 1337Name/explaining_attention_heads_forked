from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Iterable, Mapping

import numpy as np
import torch

import functools

Head = tuple[int, int]  # (layer, head)

SEED = 42  #randomness for added things (program runs, baselines); seeds that reproduce the paper are in tinystories.py

def normalize_pattern(mat) -> torch.Tensor:
    """
    (taken from paper attn impl )
    Causal-mask, clip negatives, row-normalize; degenerate rows -> one-hot
    on the first position (the only always-causal fallback)."""
    t = torch.tensor(np.asarray(mat), dtype=torch.float32)
    n = t.shape[0]
    t = t.clamp(min=0.0) * torch.tril(torch.ones(n, n))
    rs = t.sum(dim=-1, keepdim=True)
    fallback = torch.zeros(n, n)
    fallback[:, 0] = 1.0
    t = torch.where(rs > 1e-9, t / rs.clamp(min=1e-9), fallback)
    return t

@functools.cache #should never change
def load_tokenizer(model_id: str):
    # notebook used GPT2TokShim for gpt2 for whatever reason to keep in mind!
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok

@dataclass(frozen=True)
class ForwardResult:
    """ just to have seq and produced logit together """
    logits: torch.Tensor  # [1, seq, vocab]
    input_ids: torch.Tensor  # [1, seq]


@functools.cache
def all_heads(model_id: str) -> list[Head]:
    """every (layer, head) of a model nfrom its config"""
    from transformers import AutoConfig
    config = AutoConfig.from_pretrained(model_id)
    return [(l, h) for l in range(config.num_hidden_layers) for h in range(config.num_attention_heads)]


@functools.cache
def reference_model(model_id: str) -> torch.nn.Module:
    """Normal HF model in f32 eager"""
    from transformers import AutoModelForCausalLM

    return AutoModelForCausalLM.from_pretrained(
        model_id, dtype=torch.float32, attn_implementation="eager"
    ).eval()

class AttentionBackend(ABC):
    """ abstract over different models and if it use the custom hook (reproduce) or just use TL """
    def __init__(self, model_id: str):
        self.model_id = model_id
        # TL/HF each have their own but it might differ so for reproduction use HF one maybe todo changeable later
        self.tokenizer = load_tokenizer(model_id)

    def tokenize(self, seq : str) -> torch.Tensor:
        return self.tokenizer(seq, return_tensors="pt")["input_ids"]

    def logits(self, seq : str,
        patterns : Mapping[Head, np.ndarray] | None = None,
        zero_heads: Iterable[Head] = ()) -> ForwardResult:
        """ does one forward pass on the sentence seq. 
        In that the Heads in Patterns are replaced with their mapping
        The heads in zero_heads (or in both) are zeroed 

        basically wrapper for the virtual _forward()
        """

        input_ids = self.tokenize(seq)
        n = input_ids.shape[1]
        resolved: dict[Head, torch.Tensor] = {}

        if patterns is None: 
            patterns = {}
        # normalize all the attention matrices for TL 
        # the paper gpt2 code already normalizes but normalizing twice should be the same as once as per definiton 
        for head, mat in patterns.items():
            if tuple(np.shape(mat)) != (n, n): #sanity
                raise ValueError(f"head {head} in patterns has illegal shape")
            resolved[head] = normalize_pattern(mat)

        #per implementation forward pass
        logits = self._forward(input_ids, resolved, frozenset(zero_heads)) #frozenset can be key
        return ForwardResult(logits=logits.float().cpu(), input_ids=input_ids)

    @abstractmethod
    def _forward(
        self, input_ids: torch.Tensor, patterns: dict[Head, torch.Tensor], zero_heads: frozenset[Head]
    ) -> torch.Tensor:
        """Run the model with these (already normalized) patterns written into the heads; return [1, seq, vocab] logits."""

    def attention(self, text: str, heads: Iterable[Head]) -> dict[Head, np.ndarray]:
        """The real attention of these heads on text. Have a central place for the
        model and to run attention in this class instead of spread around.
        Default: a reference_model i.e. a second copy of the model. Fine for GPT-2, bad for llama, so TLBackend overwrite it"""
        with torch.no_grad():
            attentions = reference_model(self.model_id)(self.tokenize(text), output_attentions=True).attentions
        return {(l, h): attentions[l][0, h].double().numpy() for l, h in heads}

    def all_heads(self) -> list[Head]:
        """every (layer, head) of the model"""
        return all_heads(self.model_id)

    #sanity check if it actualyl works (its the same model and hooking changes it)
    # might be good to have at hand to quickly try before different models
    def check_fidelity(self, sentence: str) -> float:
        """Max logit diff between no-replace backend and HF model. Should be baically 0 """
        input_ids = self.tokenize(sentence)
        with torch.no_grad():
            ref = reference_model(self.model_id)(input_ids).logits.float()
        return float((ref - self.logits(sentence).logits).abs().max())

    def check_hook_works(self, sentence: str, head: Head = (0, 0)) -> float:
        """Max logit diff when replacing a head with some hardcoded (1hot). Should be noticeably non-zero"""
        n = self.tokenize(sentence).shape[1]
        one_hot = np.zeros((n, n))
        one_hot[:, 0] = 1.0
        before = self.logits(sentence).logits
        after = self.logits(sentence, {head: one_hot}).logits
        return float((after - before).abs().max())

    def run_checks(self, sentence : str):
        identity = self.check_fidelity(sentence)
        change = self.check_hook_works(sentence)

        #numbers opus gave
        identity_th = 1e-3
        change_th = 1e-2
        assert identity < identity_th
        assert change > change_th


    def close(self) -> None:
        """implement when needed, only if use multiple models etc but backend owns so should close""" 
    # enable use in with block
    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        self.close()