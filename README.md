# guiAgent_OSworld_benchmark

Legacy GUIAgent benchmark connector for OSWorld evaluation.

This repository contains a GUI agent implementation that can be connected to OSWorld through a bridge module. The current validated flow is:

```text
OSWorld run.py
→ DesktopEnv / VMware Ubuntu
→ GUIAgentOSWorld.predict()
→ VLM screenshot input
→ GUI action generation
→ OSWorld pyautogui execution
→ OSWorld evaluator
→ result logging


