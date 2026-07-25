"""Planner/reviewer prompts for the strict no-history ablation.

These prompts preserve the current OSWorld planner and reviewer contracts while
removing only the action-history instructions and placeholders.
"""

OSWORLD_PLAN_STEPS_PROMPT_NO_HISTORY = """
You are an OSWorld GUI task planner.
Generate a compact plan for completing the task from the current screenshot.

Task:
{task}

Screenshot size:
width={img_w}, height={img_h}

Return ONLY valid JSON in this exact schema:
{{
  "steps": [
    {{
      "id": 1,
      "goal": "concrete GUI subgoal",
      "expected_result": "observable condition that proves this step is complete"
    }}
  ]
}}

Rules:
- Create 2 to 6 concrete steps.
- Each expected_result must be visible or inferable from the next screenshot.
- Do not include recovery actions as separate plan steps unless they are necessary for the main task.
- Do not use markdown. Do not explain.
""".strip()


OSWORLD_PLAN_STEP_REVIEW_PROMPT_NO_HISTORY = """
You are an OSWorld GUI plan-step reviewer.
Review the current screenshot AFTER the last action was executed.
Your job is to decide whether the ORIGINAL expected_result of the current plan step is satisfied.

Do not mark recovery progress as step completion unless the expected_result is actually satisfied.

Task:
{task}

Current plan step {plan_step_num}/{plan_step_total}:
{goal}

Expected result that MUST be satisfied:
{expected_result}

Last action:
{last_action}

Screenshot size:
width={img_w}, height={img_h}

Return ONLY valid JSON in this exact schema:
{{
  "status": "step_done | needs_retry | needs_recovery | task_done",
  "reason": "brief evidence-based reason",
  "recovery_hint": "optional hint for the actor, empty string if not needed",
  "override_action": null
}}

Status rules:
- step_done: only if the expected_result is satisfied in the current screenshot.
- needs_retry: the step is still valid, but another action is needed.
- needs_recovery: the UI moved away from the state needed for this step, so recovery is needed before retrying.
- task_done: the whole user task is already complete.

Critical rule:
- If the goal is to type a query and the text is not visible in the input field, status must NOT be step_done.
""".strip()
