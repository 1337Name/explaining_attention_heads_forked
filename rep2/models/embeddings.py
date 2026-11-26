"""save the input-embedding matrix (one row per vocabulary token) without loading the model. 
For the program helper embedding_similarity """
import os
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent.parent / "out" / "embeddings"
NAMES = ("wte.weight", "embed_tokens.weight")  # GPT-2 / LLaMA, Gemma; a tensor name ending in one of these


def embeddings(model_id: str) -> np.ndarray:
    """[vocab, d_model] float32, read-only (memory-mapped)"""
    path = OUT / f"{model_id.replace('/', '__')}.npy"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")  
        with open(tmp, "wb") as f:
            np.save(f, _read(model_id))
        os.replace(tmp, path)
    return np.load(path, mmap_mode="r")


def _read(model_id):
    from huggingface_hub import hf_hub_download, list_repo_files
    from safetensors import safe_open

    files = list_repo_files(model_id)
    if "model.safetensors.index.json" in files:  # sharded
        import json
        weight_map = json.loads(Path(hf_hub_download(model_id, "model.safetensors.index.json")).read_text())["weight_map"]
        name = next(k for k in weight_map if k.endswith(NAMES))
        shard = weight_map[name]
    elif "model.safetensors" in files:
        shard, name = "model.safetensors", None
    else:  # .bin weights
        from transformers import AutoModel
        return AutoModel.from_pretrained(model_id).get_input_embeddings().weight.detach().float().numpy()
    with safe_open(hf_hub_download(model_id, shard), "pt") as f:
        name = name or next(k for k in f.keys() if k.endswith(NAMES))
        return f.get_tensor(name).float().numpy()
