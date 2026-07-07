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
    model_backend: str = "qwen3vl"
    model_path: str = "Qwen/Qwen3-VL-8B-Instruct"

    # generation
    planner_max_new_tokens: int = 650
    actor_max_new_tokens: int = 256
    reviewer_max_new_tokens: int = 220

    # prompt history
    history_n: int = 4

    # Qwen3-style act-only prompt options
    coordinate_type: str = "relative"  # "relative" uses 1000x1000 virtual coordinates
    max_tokens: int = 1500
    temperature: float = 0.0
    top_p: float = 0.9

    @staticmethod
    def from_env() -> "AgentConfig":
        cfg = AgentConfig()
        cfg.tmp_dir = os.getenv("TMP_DIR", cfg.tmp_dir)
        cfg.max_iters = int(os.getenv("MAX_ITERS", cfg.max_iters))
        cfg.max_step_fails = int(os.getenv("MAX_STEP_FAILS", cfg.max_step_fails))
        cfg.verbose = bool(int(os.getenv("VERBOSE", "1")))
        cfg.allow_truncated = bool(int(os.getenv("ALLOW_TRUNCATED", "0")))
        cfg.screenshot_retries = int(os.getenv("SCREENSHOT_RETRIES", cfg.screenshot_retries))
        cfg.history_n = int(os.getenv("HISTORY_N", cfg.history_n))
        cfg.coordinate_type = os.getenv("COORDINATE_TYPE", cfg.coordinate_type)
        cfg.max_tokens = int(os.getenv("MAX_TOKENS", cfg.max_tokens))
        cfg.temperature = float(os.getenv("TEMPERATURE", cfg.temperature))
        cfg.top_p = float(os.getenv("TOP_P", cfg.top_p))

        cfg.model_backend = os.getenv("MODEL_BACKEND", cfg.model_backend)
        cfg.model_path = os.getenv("MODEL_PATH", cfg.model_path)
        return cfg
