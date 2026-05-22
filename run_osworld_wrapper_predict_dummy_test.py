from PIL import Image

import gui_agent.osworld.agent_wrapper as wrapper_module
from gui_agent.osworld import GUIAgentOSWorld


class FakeVLM:
    def __init__(self):
        self.call_count = 0

    def generate(self, image_path: str, prompt: str, max_new_tokens: int = 256) -> str:
        self.call_count += 1

        print(f"[MOCK VLM] call_count={self.call_count}")
        print(f"[MOCK VLM] image_path={image_path}")
        print(f"[MOCK VLM] prompt_head={prompt[:120].replace(chr(10), ' ')}...")

        # First VLM call is usually planner.
        if self.call_count == 1:
            return '''
            {
              "steps": [
                {"id": 1, "goal": "Click the test button"}
              ]
            }
            '''

        # Second VLM call is usually actor.
        return '''
        {
          "action": "click",
          "x": 100,
          "y": 200,
          "button": "left",
          "clicks": 1
        }
        '''


def fake_load_vlm(backend: str, model_path: str):
    print(f"[MOCK] load_vlm called with backend={backend}, model_path={model_path}")
    return FakeVLM()


def make_dummy_obs():
    # OSWorld obs처럼 screenshot key를 가진 dict를 만든다.
    # obs_adapter.py가 PIL.Image도 처리할 수 있어야 한다.
    img = Image.new("RGB", (1280, 720), color=(240, 240, 240))
    return {
        "screenshot": img,
        "accessibility_tree": "",
        "terminal": "",
    }


def main():
    print("[TEST] GUIAgentOSWorld predict() with dummy OSWorld obs")

    # Prevent actual Qwen model loading.
    wrapper_module.load_vlm = fake_load_vlm

    agent = GUIAgentOSWorld(
        model_name="gui-agent-qwen25vl",
        observation_type="screenshot",
        max_steps=15,
        client_password="password",
    )

    obs = make_dummy_obs()
    instruction = "Click the test button."

    response, actions = agent.predict(instruction, obs)

    print("\n[RESULT]")
    print("response:", response)
    print("actions:", actions)
    print("state:", agent.state)
    print("history:", agent.history)

    assert isinstance(response, str)
    assert isinstance(actions, list)
    assert len(actions) >= 1
    assert actions[0].startswith("pyautogui.click")
    assert agent.state is not None
    assert agent.state.get("steps")
    assert agent.state.get("last_action", {}).get("action") == "click"

    print("\n[PASS] GUIAgentOSWorld predict dummy obs test passed")


if __name__ == "__main__":
    main()