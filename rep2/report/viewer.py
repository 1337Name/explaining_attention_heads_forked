
from __future__ import annotations

import json
from pathlib import Path

from ..models.base import normalize_pattern

TEMPLATE = Path(__file__).with_name("viewer_template.html")


def write_viewer(path : Path, texts, sources, heads, tokenizer):
    """ for each (item, source head) give attention matrix
    text = {name : (context, target), ...}, target None: no split
    sources = {name : PatternSouce(**args)}
    heads: {head: label}
    """
    data = {"heads": {f"{l}.{h}": label for (l, h), label in heads.items()}, "texts": []}
    for name, (context, target) in texts.items():
        text = context if target is None else context + " " + target
        ids = tokenizer(text)["input_ids"]
        attention = {}
        for source_name, source in sources.items():
            attention[source_name] = {}
            for l, h in heads:
                m = source((l,h),text) # get mx
                if m is not None: #anity hceck
                    m = normalize_pattern(m).numpy() # what the model actually gets
                    # round allt he rersults so is better
                    attention[source_name][f"{l}.{h}"] = [[round(100*v) for v in row[:i+1]] for i, row in enumerate(m)]
        data["texts"].append({
            "name": name,
            "tokens": [tokenizer.decode([i]) for i in ids],
            "boundary": None if target is None else len(tokenizer(context)["input_ids"]),
            "attention": attention,
        })
    Path(path).write_text(TEMPLATE.read_text().replace("/*DATA*/null", json.dumps(data, separators=(",", ":"))))
