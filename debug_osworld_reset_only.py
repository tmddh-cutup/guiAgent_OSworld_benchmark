from __future__ import annotations

import argparse
import os

from gui_agent.config import AgentConfig
from gui_agent.osworld.env_adapter import OSWorldEnvAdapter
from run_osworld_gui_agent import make_osworld_env_safe, load_task_config


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task_config_path", type=str, required=True)
    parser.add_argument("--provider_name", type=str, default="vmware")
    parser.add_argument("--path_to_vm", type=str, required=True)
    parser.add_argument("--snapshot_name", type=str, default="init_state")
    args = parser.parse_args()

    cfg = AgentConfig.from_env()

    print("[TEST] OSWorld DesktopEnv reset-only")
    print("[TEST] task_config_path:", args.task_config_path)
    print("[TEST] provider_name:", args.provider_name)
    print("[TEST] path_to_vm:", args.path_to_vm)
    print("[TEST] snapshot_name:", args.snapshot_name)

    task_config = load_task_config(args.task_config_path)

    env = make_osworld_env_safe(args)
    env_adapter = OSWorldEnvAdapter(
        env=env,
        tmp_dir=cfg.tmp_dir,
        verbose=True,
    )

    try:
        reset_out = env_adapter.reset(task_config=task_config)
        print("[OK] env.reset() completed")
        print("[INFO] reset_out keys:", list(reset_out.keys()))

        meta = env_adapter.save_current_screenshot(prefix="reset_smoke")
        print("[OK] screenshot saved")
        print("[INFO] screenshot meta:", meta)

    finally:
        if hasattr(env, "close"):
            try:
                env.close()
                print("[OK] env.close() completed")
            except Exception as e:
                print("[WARN] env.close() failed:", type(e).__name__, e)


if __name__ == "__main__":
    main()
