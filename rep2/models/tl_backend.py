"""lets TL TransformerBridge do the actual hooking, dont have to do teh reimplement attention and install steps
Recommended probably for further models as attention alo gets more complicated and error prone
 https://transformerlensorg.github.io/TransformerLens/generated/transformer_bridge_models.html
 basically can access 15k models and some of them models been verified more thoroughly / its given when theres a problem in fidelity to the HF model
"""
from __future__ import annotations

import torch

from .base import AttentionBackend, Head

from functools import partial

def write_patterns(pattern, hook, layer, patterns, zero_heads):
    """ pattern: [batch, head, dest_pos, src_pos]
        pattern of how to hook
        hook: self, point wherre its registered  , so it basically where its called from ( thus could deduce the layer from itb but passing it seems moree verbose/intentful)
        https://transformerlensorg.github.io/TransformerLens/generated/code/transformer_lens.hook_points.html#transformer_lens.hook_points.HookPoint
        hook is thu not used but its how transformerlens calls it for cases whee you dont "know" the hook per head"""
    for (l, h), mat in patterns.items():
        if l == layer:
            pattern[:, h] = mat.to(pattern.device)
    for l, h in zero_heads:
        if l == layer:
            pattern[:, h] = 0.0
    return pattern

class TLBackend(AttentionBackend):
    def __init__(self, model_id: str, dtype = torch.float32, device = "cpu") -> None:
        super().__init__(model_id)

        from transformer_lens.model_bridge import TransformerBridge
        self._device = device
        self._bridge = TransformerBridge.boot_transformers(model_id, device=device, dtype=dtype)

    def _forward(self, input_ids: torch.Tensor, patterns: dict, zero_heads: frozenset) -> torch.Tensor:
        """ putting the hook is made by the TL but need to make the hooks and the run the forward pass witht hem"""

        # get all relevant layer
        layers = {layer for layer, _ in patterns} | {layer for layer, _ in zero_heads}

        """
        def make_hook(layer: int): # returns function
            def hook(pattern : torch.Tensor, hook) -> torch.Tensor:
                for (li, hi), mat in patterns.items():
                    if li == layer:
                        pattern[:, hi] = mat.to(dtype=pattern.dtype, device=pattern.device)
                for li, hi in zero_heads:
                    if li == layer:
                        pattern[:, hi] = 0.0
                return pattern

            return hook
        """
        #create hooks
        fwd_hooks = [
            (f"blocks.{l}.attn.hook_pattern",
             partial(write_patterns, layer=l, patterns=patterns, zero_heads=zero_heads))
            for l in sorted(layers)
        ]
        #run with hooks & return
        with torch.no_grad():
            return self._bridge.run_with_hooks(
                input_ids.to(self._device), fwd_hooks=fwd_hooks, return_type="logits"
            )

    def attention(self, text, heads):
        """Real attention"""
        heads = list(heads)
        names = {f"blocks.{l}.attn.hook_pattern" for l, _ in heads}
        with torch.no_grad():
            _, cache = self._bridge.run_with_cache(self.tokenize(text).to(self._device), names_filter=lambda n: n in names)
        return {(l, h): cache[f"blocks.{l}.attn.hook_pattern"][0, h].to(torch.float64).cpu().numpy() for l, h in heads}




