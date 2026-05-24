from PIL import Image, ImageDraw

from gui_agent.osworld import GUIAgentOSWorld


def make_dummy_obs():
    img = Image.new("RGB", (1280, 720), color=(245, 245, 245))
    draw = ImageDraw.Draw(img)

    # Fake GUI button
    draw.rectangle((500, 300, 780, 390), outline=(0, 0, 0), width=4)
    draw.text((585, 335), "Test Button", fill=(0, 0, 0))

    return {
        "screenshot": img,
        "accessibility_tree": "",
        "terminal": "",
    }


def main():
    print("[TEST] GUIAgentOSWorld real VLM predict test")

    agent = GUIAgentOSWorld(
        model_name="gui-agent-qwen25vl",
        observation_type="screenshot",
        max_steps=15,
        client_password="password",
    )

    instruction = "Click the Test Button."
    obs = make_dummy_obs()

    response, actions = agent.predict(instruction, obs)

    print("\n[RESULT]")
    print("response:", response)
    print("actions:", actions)
    print("state:", agent.state)
    print("history:", agent.history)


if __name__ == "__main__":
    main()