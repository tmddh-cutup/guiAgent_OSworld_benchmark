"""OSWorld observation의 screenshot을 기존 VLM이 읽을 수 있는 PNG 파일로 저장한다."""

from __future__ import annotations

import base64
import os
import tempfile
import time
import uuid
from io import BytesIO
from typing import Any, Dict, Tuple

import numpy as np
from PIL import Image


def save_osworld_screenshot(obs: Dict[str, Any], prefix: str = "osworld_obs") -> Tuple[str, int, int]:
    """
    Save OSWorld observation screenshot into a local PNG file.

    OSWorld versions may return screenshot as:
      - PIL.Image.Image
      - numpy.ndarray
      - bytes
      - base64 string

    Returns:
      (path, width, height)
    """
    if not isinstance(obs, dict):
        raise ValueError(f"OSWorld obs must be dict, got {type(obs)}")

    screenshot = obs.get("screenshot")
    if screenshot is None:
        raise ValueError("OSWorld obs does not contain 'screenshot'")

    img = _to_pil_image(screenshot).convert("RGB")

    tmp_dir = os.path.join(tempfile.gettempdir(), "gui_agent_osworld_obs")
    os.makedirs(tmp_dir, exist_ok=True)

    filename = f"{prefix}_{int(time.time() * 1000)}_{uuid.uuid4().hex[:8]}.png"
    path = os.path.join(tmp_dir, filename)
    img.save(path, format="PNG")

    return path, img.width, img.height


def _to_pil_image(screenshot: Any) -> Image.Image:
    if isinstance(screenshot, Image.Image):
        return screenshot

    if isinstance(screenshot, np.ndarray):
        return Image.fromarray(screenshot)

    if isinstance(screenshot, bytes):
        return Image.open(BytesIO(screenshot))

    if isinstance(screenshot, str):
        # base64 string or data URI
        if screenshot.startswith("data:image"):
            screenshot = screenshot.split(",", 1)[1]
        raw = base64.b64decode(screenshot)
        return Image.open(BytesIO(raw))

    raise ValueError(f"Unsupported screenshot type: {type(screenshot)}")