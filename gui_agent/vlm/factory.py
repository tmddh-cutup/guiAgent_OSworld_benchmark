from .base import BaseVLM
from .qwen25vl import Qwen25VL

def load_vlm(backend: str, model_path: str) -> BaseVLM:
    backend = backend.lower()
    if backend == "qwen25vl":
        return Qwen25VL(model_path)
    raise ValueError(f"Unknown backend: {backend}")
