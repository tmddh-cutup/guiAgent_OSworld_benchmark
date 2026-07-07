import os
from typing import Any, Dict, List

import torch
from .base import BaseVLM

class Qwen25VL(BaseVLM):
    def __init__(self, model_path: str):
        from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
        from qwen_vl_utils import process_vision_info

        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_path,
        torch_dtype=torch.float16,
        device_map=None  # auto 쓰지 말고
        )
        self.model = self.model.to("cuda")
        self.model.eval()

        self.processor = AutoProcessor.from_pretrained(model_path)
        self.process_vision_info = process_vision_info

    def generate_multi(self, before_image: str, after_image: str, prompt: str, max_new_tokens: int = 256) -> str:
        before_path = os.path.abspath(before_image)
        after_path = os.path.abspath(after_image)

        messages = [{
            "role": "user",
            "content": [
                {"type": "text", "text": "BEFORE screenshot"},
                {"type": "image", "image": f"file://{before_path}"},
                {"type": "text", "text": "AFTER screenshot:"},
                {"type": "image", "image": f"file://{after_path}"},
                {"type": "text", "text": prompt},
            ],
        }]

        text = self.processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

        image_inputs, video_inputs = self.process_vision_info(messages)

        inputs = self.processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        ).to(self.model.device)

        with torch.no_grad():
            gen_ids = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
            )
        
        trimmed = [
            out[len(inp):] for inp, out in zip(inputs.input_ids, gen_ids)
        ]

        return self.processor.batch_decode(
            trimmed,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0]


    def generate_messages(self, messages: List[Dict[str, Any]], max_new_tokens: int = 256) -> str:
        """Generate from an already-built chat message list."""
        normalized = []
        for message in messages:
            content = []
            for part in message.get("content", []):
                if isinstance(part, dict) and part.get("type") == "image":
                    image_path = str(part.get("image", ""))
                    if image_path and not image_path.startswith(("file://", "http://", "https://", "data:")):
                        image_path = f"file://{os.path.abspath(image_path)}"
                    content.append({**part, "image": image_path})
                else:
                    content.append(part)
            normalized.append({**message, "content": content})

        text = self.processor.apply_chat_template(
            normalized,
            tokenize=False,
            add_generation_prompt=True,
        )
        image_inputs, video_inputs = self.process_vision_info(normalized)

        inputs = self.processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        ).to(self.model.device)

        with torch.no_grad():
            gen_ids = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
            )

        trimmed = [out[len(inp):] for inp, out in zip(inputs.input_ids, gen_ids)]
        return self.processor.batch_decode(
            trimmed,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0]

    def generate(self, image_path: str, prompt: str, max_new_tokens: int = 256) -> str:
        abs_path = os.path.abspath(image_path)
        messages = [{
            "role": "user",
            "content": [
                {"type": "image", "image": f"file://{abs_path}"},
                {"type": "text", "text": prompt},
            ],
        }]

        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        image_inputs, video_inputs = self.process_vision_info(messages)

        inputs = self.processor(
        text=[text],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
        )
        
        inputs = inputs.to("cuda")

        with torch.no_grad():
            gen_ids = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)

        trimmed = [out[len(inp):] for inp, out in zip(inputs.input_ids, gen_ids)]
        return self.processor.batch_decode(trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
