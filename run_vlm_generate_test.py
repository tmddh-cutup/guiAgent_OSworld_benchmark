import os
from PIL import Image, ImageDraw

from gui_agent.config import AgentConfig
from gui_agent.vlm.factory import load_vlm


def make_test_image(path: str):
    img = Image.new("RGB", (800, 450), color=(245, 245, 245))
    draw = ImageDraw.Draw(img)
    draw.rectangle((300, 180, 500, 250), outline=(0, 0, 0), width=3)
    draw.text((350, 205), "Test Button", fill=(0, 0, 0))
    img.save(path)


def main():
    cfg = AgentConfig.from_env()
    image_path = os.path.abspath("tmp_vlm_test_button.png")
    make_test_image(image_path)

    print("[TEST] VLM generate test")
    print("image_path:", image_path)

    vlm = load_vlm(cfg.model_backend, cfg.model_path)

    prompt = """
You are looking at a GUI screenshot.
Describe the visible button in one short sentence.
"""

    out = vlm.generate(image_path, prompt, max_new_tokens=64)

    print("[OUTPUT]")
    print(out)


if __name__ == "__main__":
    main()