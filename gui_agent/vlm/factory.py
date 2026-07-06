from .base import BaseVLM
from .qwen25vl import Qwen25VL
from .qwen3vl import Qwen3VL

def load_vlm(backend: str, model_path: str) -> BaseVLM:
    backend = backend.lower()
    
    if backend in {"qwen25vl", "qwen25-vl", "qwen25_vl"}:
        return Qwen25VL(model_path)
    
    if backend in {"qwen3vl", "qwen3-vl", "qwen3_vl"}:
        return Qwen3VL(model_path)
    
    raise ValueError(f"Unknown backend: {backend}")
