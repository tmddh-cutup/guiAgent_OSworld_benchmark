from gui_agent.config import AgentConfig
from gui_agent.vlm.factory import load_vlm


def main():
    cfg = AgentConfig.from_env()

    print("[TEST] VLM load test")
    print("backend:", cfg.model_backend)
    print("model_path:", cfg.model_path)

    vlm = load_vlm(cfg.model_backend, cfg.model_path)

    print("[OK] VLM loaded")
    print("vlm type:", type(vlm))


if __name__ == "__main__":
    main()