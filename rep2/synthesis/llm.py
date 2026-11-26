""" All things to do with llm/claude api 
should be in general thread safe/doesnt matter its just about cache and that shoudlnt happen"""

import hashlib
import json 
from pathlib import Path 
import anthropic

from ..evaluation.storage import write_atomic

#should be right?=
PRICES = {"claude-haiku-5-5": (0.10e-6, 0.50e-6), "claude-sonnet-5-5": (2e-6, 10e-6), "claude-opus-5-5": (4e-6, 20e-6)}

class LLM:
    def __init__(self, model="claude-haiku-5-5", cache_dir = None, max_tokens = 16000): # non-streaming: SDK refuses above ~21k
        self.model = model
        self.cache_dir = cache_dir
        self.max_tokens = max_tokens
        self.client = anthropic.Anthropic(max_retries=5)

    def __call__(self, prompt, sample=0):
        """sample: keyed per prompt pe sample i.e. can use sample to get a new ssample"""
        path = self._cache_path(prompt, sample)
        hit = _read_cache(path)
        if hit is not None:
            #cache hit
            return hit["text"], {**hit["usage"], "cost" : 0.0, "cached": True}
        #see quickstart guid
        msg = self.client.messages.create(model = self.model, max_tokens = self.max_tokens,
                                        messages=[{"role":"user", "content":prompt}])
        text = "".join(block.text for block in msg.content if block.type == "text")
        # for statitsic
        usage = {"input_tokens" : msg.usage.input_tokens, "output_tokens": msg.usage.output_tokens, "stop_reason":msg.stop_reason}
        if path:
            #put cache: complete file or none, even if the job is killed meanwhile
            write_atomic(path, json.dumps({"model":self.model, "prompt":prompt, "text":text,"usage":usage}).encode())
        price_in, price_out = PRICES[self.model]
        cost = usage["input_tokens"]*price_in + usage["output_tokens"]*price_out 
        return text, {**usage, "cost":cost, "cached":False}

    def _cache_path(self, prompt, sample):
        """ if enabled key sha256 per prompt, save a file"""
        if self.cache_dir is None:
            """ no cache"""
            return None
        tag = f"{self.model}\n{prompt}" if sample == 0 else f"{self.model}\n{sample}\n{prompt}"  # sample 0 = old keys
        key = hashlib.sha256(tag.encode()).hexdigest()
        return self.cache_dir / f"{key}.json"


def _read_cache(path):
    """the cached answer, or None: no cache, not asked yet, or a broken file (an older, non-atomic write killed
    midway) -- then the LLM is simply asked again and the file rewritten"""
    if not path or not path.exists():
        return None
    try:
        return json.loads(path.read_text())
    except (json.JSONDecodeError, UnicodeDecodeError):
        return None
