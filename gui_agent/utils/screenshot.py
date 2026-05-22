import os
import time
import uuid
from typing import Any, Dict
from PIL import ImageGrab, Image, ImageFile

def init_pil(allow_truncated: bool) -> None:
    ImageFile.LOAD_TRUNCATED_IMAGES = allow_truncated

def _atomic_save_png(img: Image.Image, final_path: str) -> None:
    tmp_path = final_path + ".tmp"
    img.save(tmp_path, format="PNG")
    os.replace(tmp_path, final_path)

def capture_screenshot_unique(tmp_dir: str, prefix: str, retries: int = 6) -> Dict[str, Any]:
    os.makedirs(tmp_dir, exist_ok=True)
    for _ in range(retries):
        name = f"{prefix}_{int(time.time()*1000)}_{uuid.uuid4().hex[:8]}.png"
        path = os.path.join(tmp_dir, name)

        img = ImageGrab.grab()
        _atomic_save_png(img, path)

        try:
            with Image.open(path) as im:
                im.load()
                w, h = im.size
            if os.path.getsize(path) > 1024:
                return {"path": path, "img_w": w, "img_h": h}
        except Exception:
            time.sleep(0.05)

    raise RuntimeError("Failed to capture a valid screenshot after retries.")
