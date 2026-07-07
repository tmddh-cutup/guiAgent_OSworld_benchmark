from __future__ import annotations

from typing import Any, Dict, List


class BaseVLM:
    def generate(self, image_path: str, prompt: str, max_new_tokens: int = 256) -> str:
        raise NotImplementedError
    
    def generate_multi(
        self,
        before_image: str,
        after_image: str,
        prompt: str,
        max_new_tokens: int = 256,
    ) -> str:
        raise NotImplementedError

    def generate_messages(self, messages: List[Dict[str, Any]], max_new_tokens: int = 256) -> str:
        raise NotImplementedError
