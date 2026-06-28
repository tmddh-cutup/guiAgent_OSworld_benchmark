from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Dict

from gui_agent.config import AgentConfig
from gui_agent.vlm.factory import load_vlm
from gui_agent.utils.json_extract import extract_json
from gui_agent.osworld.env_adapter import OSWorldEnvAdapter
from gui_agent.osworld.action_adapter import OSWorldActionAdapter
from run_osworld_gui_agent import make_osworld_env_safe, load_task_config


PROBE_PROMPT = """You are controlling an Ubuntu desktop through OSWorld.

Diagnostic test:
Return exactly this JSON action and nothing else:

{{"action": "type", "text": "women's Nike jerseys over $60", "enter": true, "clear": true}}

Rules:
- Return JSON only.
- Do not include explanation.
- Do not use markdown.

Screenshot size:
width={img_w}
height={img_h}

OSWorld task:
{task}
"""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task_config_path", type=str, required=True)
    parser.add_argument("--provider_name", type=str, default="vmware")
    parser.add_argument("--path_to_vm", type=str, required=True)
    parser.add_argument("--snapshot_name", type=str, default="init_state")
    parser.add_argument("--execute", type=int, default=1, help="1이면 VLM action을 실제 OSWorld env.step으로 실행")
    args = parser.parse_args()

    cfg = AgentConfig.from_env()

    print("[PROBE] OSWorld VLM execute probe")
    print("[PROBE] model_backend:", cfg.model_backend)
    print("[PROBE] model_path:", cfg.model_path)
    print("[PROBE] task_config_path:", args.task_config_path)
    print("[PROBE] path_to_vm:", args.path_to_vm)
    print("[PROBE] snapshot_name:", args.snapshot_name)

    task_config = load_task_config(args.task_config_path)

    env = make_osworld_env_safe(args)
    env_adapter = OSWorldEnvAdapter(
        env=env,
        tmp_dir=cfg.tmp_dir,
        verbose=True,
    )
    action_adapter = OSWorldActionAdapter(verbose=True)

    try:
        reset_out = env_adapter.reset(task_config=task_config)
        task_text = reset_out.get("task") or task_config.get("instruction", "")

        print("[PROBE] env.reset OK")
        print("[PROBE] task:", task_text)

        before = env_adapter.save_current_screenshot(prefix="probe_before")
        before_path = before["path"]
        print("[PROBE] before screenshot:", before)
        print("[PROBE] before screenshot exists:", Path(before_path).exists())

        vlm = load_vlm(cfg.model_backend, cfg.model_path)

        prompt = PROBE_PROMPT.format(
            task=task_text,
            img_w=before["img_w"],
            img_h=before["img_h"],
        )

        print("[PROBE] calling VLM.generate(image_path=before_screenshot)")
        raw = vlm.generate(
            before_path,
            prompt,
            max_new_tokens=128,
        )
        print("[PROBE] raw VLM output:")
        print(raw)

        action = extract_json(raw)
        print("[PROBE] parsed action:", action)

        if not isinstance(action, dict) or "action" not in action:
            raise ValueError(f"VLM returned invalid action: {action!r}")

        env_action = action_adapter.to_env_action(action)
        print("[PROBE] env_action:", env_action)

        if int(args.execute) == 1:
            print("[PROBE] executing action through OSWorldEnvAdapter.step()")
            step_out = env_adapter.step(env_action)
            print("[PROBE] step_out keys:", list(step_out.keys()))
            print("[PROBE] reward:", step_out.get("reward"))
            print("[PROBE] done:", step_out.get("done"))
            print("[PROBE] info:", step_out.get("info"))

            after = env_adapter.save_current_screenshot(prefix="probe_after")
            print("[PROBE] after screenshot:", after)
            print("[PROBE] after screenshot exists:", Path(after["path"]).exists())
        else:
            print("[PROBE] execute=0, action was not executed.")

        print("[PROBE] SUCCESS")

    finally:
        if hasattr(env, "close"):
            try:
                env.close()
                print("[PROBE] env.close OK")
            except Exception as exc:
                print("[PROBE][WARN] env.close failed:", type(exc).__name__, exc)


if __name__ == "__main__":
    main()
