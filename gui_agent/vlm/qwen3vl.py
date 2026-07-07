from __future__ import annotations

import os
from typing import Any, Dict, List

import torch

from .base import BaseVLM


class Qwen3VL(BaseVLM):
    """Local Hugging Face Qwen3-VL client for screenshot -> text generation."""

    def __init__(self, model_path: str):
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

        self.model_path = model_path
        self.processor = AutoProcessor.from_pretrained(model_path)

        dtype_name = os.getenv("TORCH_DTYPE", "float16").lower()
        dtype = {
            "float16": torch.float16,
            "fp16": torch.float16,
            "bfloat16": torch.bfloat16,
            "bf16": torch.bfloat16,
            "float32": torch.float32,
            "fp32": torch.float32,
            "auto": "auto",
        }.get(dtype_name, torch.float16)

        common_kwargs = {
            "device_map": os.getenv("DEVICE_MAP", "auto"),
            "attn_implementation": os.getenv("ATTN_IMPLEMENTATION", "sdpa"),
        }

        try:
            self.model = Qwen3VLForConditionalGeneration.from_pretrained(
                model_path,
                dtype=dtype,
                **common_kwargs,
            )
        except TypeError:
            self.model = Qwen3VLForConditionalGeneration.from_pretrained(
                model_path,
                torch_dtype=dtype,
                **common_kwargs,
            )

        self.model.eval()

    def _image_item(self, image_path: str) -> Dict[str, str]:
        abs_path = os.path.abspath(image_path)
        return {"type": "image", "image": abs_path}

    def _generate_from_messages(self, messages: List[Dict[str, Any]], max_new_tokens: int) -> str:
        inputs = self.processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        )

        inputs.pop("token_type_ids", None)
        inputs = inputs.to(self.model.device)

        with torch.inference_mode():
            generated_ids = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
            )

        generated_ids_trimmed = [
            out_ids[len(in_ids):]
            for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]

        return self.processor.batch_decode(
            generated_ids_trimmed,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0]

    def generate_messages(self, messages: List[Dict[str, Any]], max_new_tokens: int = 256) -> str:
        return self._generate_from_messages(messages, max_new_tokens=max_new_tokens)

    def generate(self, image_path: str, prompt: str, max_new_tokens: int = 256) -> str:
        messages = [
            {
                "role": "user",
                "content": [
                    self._image_item(image_path),
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        return self.generate_messages(messages, max_new_tokens=max_new_tokens)

    def generate_multi(
        self,
        before_image: str,
        after_image: str,
        prompt: str,
        max_new_tokens: int = 256,
    ) -> str:
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "BEFORE screenshot:"},
                    self._image_item(before_image),
                    {"type": "text", "text": "AFTER screenshot:"},
                    self._image_item(after_image),
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        return self._generate_from_messages(messages, max_new_tokens=max_new_tokens)