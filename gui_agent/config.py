import os
from dataclasses import dataclass

def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "y", "on"}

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

    # Legacy prompt-history option. Kept for backward compatibility with
    # existing OSWorld commands that still pass --history_n.
    history_n: int = 3

    # Split history limits. The current screenshot is always supplied in
    # addition to screenshot_history_n previous screenshots.
    action_history_n: int = 3
    screenshot_history_n: int = 1
    response_history_n: int = 1

    # Stop a completed/stalled task from consuming every remaining max_step.
    # Only clean model-generated waits are counted by default. Parser/model
    # error fallback waits are ignored so temporary inference failures do not
    # incorrectly terminate an otherwise unfinished task.
    wait_streak_limit: int = 3
    wait_streak_ignore_fallbacks: bool = True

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

        legacy_history_raw = os.getenv("HISTORY_N")
        if legacy_history_raw is not None:
            cfg.history_n = int(legacy_history_raw)
        
        # ACTION_HISTORY_N falls back to an explicitly supplied HISTORY_N so
        # old commands retain their intended action-history length.
        action_history_default = (
            cfg.history_n if legacy_history_raw is not None else cfg.action_history_n
        )
        cfg.action_history_n = int(
            os.getenv("ACTION_HISTORY_N", action_history_default)
        )
        cfg.screenshot_history_n = int(
            os.getenv("SCREENSHOT_HISTORY_N", cfg.screenshot_history_n)
        )
        cfg.response_history_n = int(
            os.getenv("RESPONSE_HISTORY_N", cfg.response_history_n)
        )

        cfg.wait_streak_limit = int(
            os.getenv("WAIT_STREAK_LIMIT", cfg.wait_streak_limit)
        )
        cfg.wait_streak_ignore_fallbacks = _env_bool(
            "WAIT_STREAK_IGNORE_FALLBACKS", cfg.wait_streak_ignore_fallbacks
        )

        cfg.coordinate_type = os.getenv("COORDINATE_TYPE", cfg.coordinate_type)
        cfg.max_tokens = int(os.getenv("MAX_TOKENS", cfg.max_tokens))
        cfg.temperature = float(os.getenv("TEMPERATURE", cfg.temperature))
        cfg.top_p = float(os.getenv("TOP_P", cfg.top_p))

        cfg.model_backend = os.getenv("MODEL_BACKEND", cfg.model_backend)
        cfg.model_path = os.getenv("MODEL_PATH", cfg.model_path)
        return cfg
