import gui_agent.osworld.agent_wrapper as wrapper_module
from gui_agent.osworld import GUIAgentOSWorld


class FakeVLM:
    def generate(self, image_path: str, prompt: str, max_new_tokens: int = 256) -> str:
        return '{"steps": [{"id": 1, "goal": "test step"}]}'


def fake_load_vlm(backend: str, model_path: str):
    print(f"[MOCK] load_vlm called with backend={backend}, model_path={model_path}")
    return FakeVLM()


def main():
    print("[TEST] GUIAgentOSWorld object creation")

    # Prevent actual Qwen model loading during this lightweight test.
    wrapper_module.load_vlm = fake_load_vlm

    agent = GUIAgentOSWorld(
        model_name="gui-agent-qwen25vl",
        observation_type="screenshot",
        max_steps=15,
        client_password="password",
    )

    print("[OK] agent created")
    print("agent type:", type(agent))
    print("model_name:", agent.model_name)
    print("observation_type:", agent.observation_type)
    print("max_steps:", agent.max_steps)
    print("state before reset:", agent.state)
    print("history before reset:", agent.history)
    print("pred_step before reset:", agent.pred_step)

    agent.reset()

    print("[OK] reset called")
    print("state after reset:", agent.state)
    print("history after reset:", agent.history)
    print("pred_step after reset:", agent.pred_step)

    assert agent.state is None
    assert agent.history == []
    assert agent.pred_step == 0

    print("[PASS] GUIAgentOSWorld object creation test passed")


if __name__ == "__main__":
    main()