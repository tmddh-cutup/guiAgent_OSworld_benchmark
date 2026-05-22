import os
from dataclasses import dataclass

@dataclass
class AgentConfig:
    tmp_dir: str = "./_tmp_gui_agent"
    max_iters: int = 80
    max_step_fails: int = 5
    verbose: bool = True

    allow_truncated: bool = False
    screenshot_retries: int = 6

    # model
    model_backend: str = "qwen25vl"
    model_path: str = "Qwen/Qwen2.5-VL-7B-Instruct"

    # generation
    planner_max_new_tokens: int = 650
    actor_max_new_tokens: int = 220
    reviewer_max_new_tokens: int = 180

    @staticmethod
    def from_env() -> "AgentConfig":
        cfg = AgentConfig()
        cfg.tmp_dir = os.getenv("TMP_DIR", cfg.tmp_dir)
        cfg.max_iters = int(os.getenv("MAX_ITERS", cfg.max_iters))
        cfg.max_step_fails = int(os.getenv("MAX_STEP_FAILS", cfg.max_step_fails))
        cfg.verbose = bool(int(os.getenv("VERBOSE", "1")))
        cfg.allow_truncated = bool(int(os.getenv("ALLOW_TRUNCATED", "0")))
        cfg.screenshot_retries = int(os.getenv("SCREENSHOT_RETRIES", cfg.screenshot_retries))

        cfg.model_backend = os.getenv("MODEL_BACKEND", cfg.model_backend)
        cfg.model_path = os.getenv("MODEL_PATH", cfg.model_path)
        return cfg