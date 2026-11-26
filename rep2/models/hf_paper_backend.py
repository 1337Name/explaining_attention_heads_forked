""" hf model with own attention reimp like the paper did it """

import torch
from transformers import AutoModelForCausalLM

from .base import AttentionBackend, Head

class HFPatchBackend(AttentionBackend):
    """ patches the attention in the model itself to be hookable (patching function is passed as arg)"""
    def __init__(
        self, model_id: str, install, dtype = torch.float32, device = "cpu"
    ) -> None:
        """ install is function to call to install the patch like the paper does it (can varies by model & attn reimp used )"""
        super().__init__(model_id)
        self._model = (
            AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype, attn_implementation="eager")
            .to(device)
            .eval()
        )
        # install patch
        self._state: dict = {"assignment": {}, "pattern": None, "sentence": [""], "zero_heads": frozenset()}
        self._restore = install(self._model, self._state)

    def _forward(self, input_ids: torch.Tensor, patterns: dict, zero_heads: frozenset) -> torch.Tensor:
        #deal with the kinda stuff the paper attention does use
        self._state["assignment"] = {head: head for head in patterns}
        self._state["pattern"] = lambda head, _sentence: patterns[head].numpy()
        self._state["zero_heads"] = zero_heads
        with torch.no_grad():
            return self._model(input_ids.to(self._model.device), use_cache=False).logits


    def close(self) -> None:
        if self._restore is not None:
            self._restore()
            self._restore = None