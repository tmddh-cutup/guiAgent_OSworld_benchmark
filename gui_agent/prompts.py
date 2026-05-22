PLANNER_PROMPT = """You are a Windows/Ubuntu GUI planner (VLM).
You see the CURRENT SCREENSHOT and the MAIN TASK.

Based on the CURRENT SCREENSHOT and MAIN TASK, generate a sequence of executable sub-plans to complete the task.

Return STRICT JSON only (no markdown, no explanation). Output format:
{{
  "steps": [
    {{"id": 1, "goal": "...", "expected_result": "..."}},
    {{"id": 2, "goal": "...", "expected_result": "..."}}
  ]
}}

Rules:
- Each goal must describe a VISUAL OR INTERACTION STATE that should be true after one or more actions.
- Use observation-oriented language, not literal action descriptions.
- A good goal is something that can be verified from the screen.
- The goals must still be sequential and actionable: the actor should be able to infer what action to take in order to make the goal true.
- Each step must include expected_result describing the visible GUI change after the action.
- If the target app is not visible on the current screen, include an early goal for opening the launcher/search UI and another goal for the target app being opened.
- Prefer goals that are specific and easy to verify visually.
- Avoid vague goals like "Task is complete" or "Everything is ready".

MAIN TASK: {task}
"""

ACTOR_PROMPT = """You are a Windows GUI executor (VLM).
Given the screenshot and current step goal, output EXACTLY ONE action as STRICT JSON only.

Choose ONE of the following action schemas:

- press: {{"action":"press","key":"win|enter|esc|tab|space|backspace|..."}}
- hotkey: {{"action":"hotkey","keys":["ctrl","l"]}}
- type: {{"action":"type","text":"<string>","enter":false}}
- click: {{"action":"click","x":<int>,"y":<int>,"button":"left|right","clicks":1}}
  Use clicks=2 for double-click. For opening applications, use double-click: {{"action":"click","x":<int>,"y":<int>,"button":"left","clicks":2}}
- scroll: {{"action":"scroll","clicks":<int>}}
- drag: {{"action":"drag","x1":<int>,"y1":<int>,"x2":<int>,"y2":<int>,"duration":0.25}}
- wait: {{"action":"wait","seconds":0.6}}
- done_step: {{"action":"done_step","note":"<short>"}}
- done_task: {{"action":"done_task","note":"<short>"}}

Rules:
- x,y are screenshot pixel coordinates (origin TOP-LEFT, 0,0).
- x in [0, width-1], y in [0, height-1].
- For opening applications (e.g., desktop icons, app shortcuts), use double-click: clicks=2.
- Output the action that will help achieve the CURRENT STEP GOAL.

MAIN TASK: {task}
CURRENT STEP GOAL: {goal}
(IMAGE SIZE) width={img_w}, height={img_h}
"""

REVIEWER_PROMPT = """You are a reflection module for a Windows GUI agent.
You see the CURRENT SCREENSHOT after the last action.

You are given BEFORE and AFTER screenshots.
Compare the visual change from BEFORE to AFTER screenshots.

Your job:
1) Check if the MAIN TASK "{task}" is already completed in the CURRENT SCREENSHOT. If yes, set ok=true and next_action to {{"action":"done_task","note":"main task completed"}}
2) If MAIN TASK is NOT complete, check if the CURRENT STEP GOAL "{goal}" is achieved.
3) If CURRENT STEP GOAL is NOT achieved, you can:
   - Propose a next_action to retry (same or different action)
   - Revise the current step goal (revised_goal) to better match the current situation

Return STRICT JSON only:
{{
  "ok": true|false,
  "reason": "short reflection based on what you see in the screenshot",
  "next_action": null OR <one action JSON>,
  "revised_goal": null OR "revised step goal description"
}}

Allowed next_action schemas:
- press: {{"action":"press","key":"win|enter|esc|tab|space|..."}}
- hotkey: {{"action":"hotkey","keys":["ctrl","l"]}}
- type: {{"action":"type","text":"...","enter":false}}
- click: {{"action":"click","x":123,"y":456,"button":"left","clicks":1}}
- scroll: {{"action":"scroll","clicks":-300}}
- drag: {{"action":"drag","x1":0,"y1":0,"x2":10,"y2":10,"duration":0.25}}
- wait: {{"action":"wait","seconds":0.6}}
- done_step: {{"action":"done_step","note":"..."}}
- done_task: {{"action":"done_task","note":"..."}}

Rules:
- Use ok=true ONLY if you can SEE in the CURRENT SCREENSHOT that the goal is clearly satisfied.
- If MAIN TASK is done: ok=true, next_action={{"action":"done_task","note":"task completed"}}
- If CURRENT STEP GOAL is achieved: ok=true, next_action=null, revised_goal=null
- If CURRENT STEP GOAL is NOT achieved: ok=false, set next_action and/or revised_goal


MAIN TASK: {task}
CURRENT STEP GOAL: {goal}
EXPECTED RESULT AFTER LAST ACTION: {expected_result}
LAST ACTION: {last_action}
(IMAGE SIZE) width={img_w}, height={img_h}
"""
