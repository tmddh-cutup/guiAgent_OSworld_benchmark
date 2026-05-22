from PIL import Image

import gui_agent.osworld.agent_wrapper as wrapper_module
from gui_agent.osworld import GUIAgentOSWorld


class FakeVLM:
    def __init__(self):
        self.call_count = 0

    def generate(self, image_path: str, prompt: str, max_new_tokens: int = 256) -> str:
        self.call_count += 1

        print(f"\n[MOCK VLM] call_count={self.call_count}")
        print(f"[MOCK VLM] image_path={image_path}")
        print(f"[MOCK VLM] prompt_head={prompt[:140].replace(chr(10), ' ')}...")

        # 1st call: planner
        if self.call_count == 1:
            return """
            {
              "steps": [
                {
                  "id": 1,
                  "goal": "Click the test button",
                  "expected_result": "The test button has been clicked"
                }
              ]
            }
            """

        # 2nd call: actor
        if self.call_count == 2:
            return """
            {
              "action": "click",
              "x": 100,
              "y": 200,
              "button": "left",
              "clicks": 1
            }
            """

        # 3rd call: reviewer
        # The second predict() should call review() first because last_action exists.
        if self.call_count == 3:
            return """
            {
              "ok": true,
              "reason": "The previous click action appears to have completed the current step.",
              "next_action": {
                "action": "done_task"
              }
            }
            """

        return """
        {
          "action": "wait",
          "seconds": 1
        }
        """


def fake_load_vlm(backend: str, model_path: str):
    print(f"[MOCK] load_vlm called with backend={backend}, model_path={model_path}")
    return FakeVLM()


def make_dummy_obs(color):
    img = Image.new("RGB", (1280, 720), color=color)
    return {
        "screenshot": img,
        "accessibility_tree": "",
        "terminal": "",
    }


def main():
    print("[TEST] GUIAgentOSWorld second predict() review flow")

    # Prevent actual Qwen model loading.
    wrapper_module.load_vlm = fake_load_vlm

    agent = GUIAgentOSWorld(
        model_name="gui-agent-qwen25vl",
        observation_type="screenshot",
        max_steps=15,
        client_password="password",
    )

    instruction = "Click the test button."

    print("\n========== FIRST predict() ==========")
    obs_1 = make_dummy_obs(color=(240, 240, 240))
    response_1, actions_1 = agent.predict(instruction, obs_1)

    print("\n[FIRST RESULT]")
    print("response_1:", response_1)
    print("actions_1:", actions_1)
    print("state_after_first:", agent.state)
    print("history_after_first:", agent.history)

    assert isinstance(response_1, str)
    assert isinstance(actions_1, list)
    assert len(actions_1) == 1
    assert actions_1[0].startswith("pyautogui.click")
    assert agent.state is not None
    assert agent.state.get("last_action", {}).get("action") == "click"
    assert agent.state.get("done") is False

    print("\n========== SECOND predict() ==========")
    # This simulates the new observation after OSWorld env.step(action).
    obs_2 = make_dummy_obs(color=(220, 255, 220))
    response_2, actions_2 = agent.predict(instruction, obs_2)

    print("\n[SECOND RESULT]")
    print("response_2:", response_2)
    print("actions_2:", actions_2)
    print("state_after_second:", agent.state)
    print("history_after_second:", agent.history)

    assert isinstance(response_2, str)
    assert isinstance(actions_2, list)
    assert len(actions_2) == 1

    # Since reviewer returns ok=true and done_task, wrapper should mark internal done.
    assert agent.state.get("done") is True
    assert agent.state.get("step_idx") == 1

    # Internal done does not mean OSWorld official success.
    # The wrapper returns a no-op action while OSWorld evaluator decides reward.
    assert actions_2[0] == "time.sleep(1)"

    print("\n[PASS] GUIAgentOSWorld second predict review flow test passed")


if __name__ == "__main__":
    main()