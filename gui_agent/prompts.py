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

SINGLE_STEP_PLANNER_PROMPT = """You are a GUI planning module for a Windows/Ubuntu desktop agent.
You see the CURRENT SCREENSHOT and the MAIN TASK.

Your job is NOT to create a long plan. Your job is to decide the ONE next executable visual goal that should be pursued from the current screen.

Return STRICT JSON only (no markdown, no explanation). Output format:
{{
  "status": "continue" | "done",
  "goal": "one short actionable visual/interaction goal for the next action",
  "expected_result": "visible GUI state expected after the next action",
  "reason": "short reason based on current screenshot"
}}

Rules:
- Generate exactly one next goal, not a multi-step list.
- The goal must be actionable by one low-level GUI action such as click, type, hotkey, press, scroll, drag, or wait.
- The goal must be grounded in the CURRENT SCREENSHOT.
- Use status="done" only when the MAIN TASK is already clearly completed in the current screenshot.
- If the target app or page is not visible, the next goal should move toward opening or focusing it.
- If a browser task includes a specific URL or page target, prefer a direct address-bar/navigation goal over a generic search.
- Do not include action JSON here. The actor will convert the goal into one action.
- Avoid vague goals such as "continue", "complete the task", or "do the next step".

MAIN TASK: {task}
(IMAGE SIZE) width={img_w}, height={img_h}
"""


SINGLE_STEP_OSWORLD_PLANNER_PROMPT = """You are a GUI planning module for an OSWorld desktop benchmark agent.
You see the CURRENT SCREENSHOT and the MAIN TASK.

Your job is to produce only the ONE next executable visual goal for the current screen. This agent will execute one action, receive a new screenshot, and then ask you to plan again.

Return STRICT JSON only (no markdown, no explanation). Output format:
{{
  "status": "continue" | "done",
  "goal": "one short actionable visual/interaction goal for the next action",
  "expected_result": "visible GUI state expected after the next action",
  "reason": "short reason based on current screenshot"
}}

Rules:
- Generate exactly one next goal, not a full task plan.
- The goal must be actionable by one low-level GUI action such as click, type, hotkey, press, scroll, drag, or wait.
- The goal must be grounded in the CURRENT SCREENSHOT.
- Use status="done" only when the MAIN TASK is already clearly completed in the current screenshot.
- If OSWorld evaluator information is provided, the goal must move toward satisfying that evaluator.
- If the evaluator specifies target URLs, prefer direct address-bar navigation to the exact normalized URL.
- Do not include action JSON here. The actor will convert the goal into one action.
- Avoid vague goals such as "continue", "complete the task", or "do the next step".

MAIN TASK AND OSWORLD CONTEXT:
{task}

(IMAGE SIZE) width={img_w}, height={img_h}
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

# act-execute 구조의 Baseline Agent의 actor 노드 생성을 위한 BASELINE_ACTOR_PROMPT

BASELINE_ACTOR_PROMPT = """You are an OSWorld GUI control agent.
You receive the CURRENT SCREENSHOT and the MAIN TASK.
Your job is to output exactly ONE next GUI action as STRICT JSON only.

This is a screenshot-only action baseline:
- Do NOT create a plan.
- Do NOT review previous steps.
- Do NOT use action history.
- Choose the single next action from only the current screenshot and the main task.
- OSWorld will execute your returned action and provide a new screenshot next step.

Allowed action schemas:
- press: {{"action":"press","key":"win|enter|esc|tab|space|backspace|..."}}
- hotkey: {{"action":"hotkey","keys":["ctrl","l"]}}
- type: {{"action":"type","text":"<string>","enter":false}}
- click: {{"action":"click","x":<int>,"y":<int>,"button":"left|right","clicks":1}}
- double_click: {{"action":"double_click","x":<int>,"y":<int>}}
- scroll: {{"action":"scroll","clicks":<int>}}
- drag: {{"action":"drag","x1":<int>,"y1":<int>,"x2":<int>,"y2":<int>,"duration":0.25}}
- wait: {{"action":"wait","seconds":0.6}}
- done_task: {{"action":"done_task","note":"<short>"}}

Output examples:
{{"action":"click","x":701,"y":148,"button":"left","clicks":1}}
{{"action":"hotkey","keys":["ctrl","l"]}}
{{"action":"type","text":"natural products database","enter":true}}

Coordinate rule:
- For click and double_click, you MUST include both "x" and "y" keys.
- Never output coordinate pairs like "x":700,148.
- Correct: {{"action":"click","x":700,"y":148}}
- Incorrect: {{"action":"click","x":700,148}}

Rules:
- Return STRICT JSON only. No markdown. No explanation.
- x,y are screenshot pixel coordinates. Origin is top-left.
- x in [0, width-1], y in [0, height-1].
- Use done_task only when the requested task is visibly complete.
- If a browser URL is required, prefer hotkey ctrl+l, then type the exact full URL with enter=true.

MAIN TASK:
{task}

IMAGE SIZE: width={img_w}, height={img_h}
"""
