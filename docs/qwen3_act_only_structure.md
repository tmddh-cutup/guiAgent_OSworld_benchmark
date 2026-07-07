# Qwen3-style Act-only OSWorld Structure

## Purpose

This patch restructures the OSWorld `act_only` path so it follows the strong parts of the official Qwen3 OSWorld agent while keeping the project-level comparison architecture intact.

The target path is:

```text
OSWorld run.py
  -> agent_type=act_only
  -> gui_agent.osworld.compare_agents.GUIAgentActOnlyOSWorld.predict()
  -> gui_agent.graph_osworld_compare.build_act_only_predict_graph()
  -> gui_agent.nodes.act_only_osworld.act_only_osworld()
  -> Qwen3-style tool-call prompt
  -> parse tool_call into internal action
  -> terminal_osworld.action_to_osworld_pyautogui()
  -> OSWorld executes returned pyautogui string
```

## What changed

### 1. Prompt generation is separated from the node

New file:

```text
gui_agent/osworld/qwen3_tool_prompt.py
```

Responsibilities:

- Builds the Qwen3-style `computer_use` tool definition.
- Builds the system prompt containing `<tools>...</tools>`.
- Builds the required `Action:` + `<tool_call>...</tool_call>` response format.
- Builds multi-turn messages with previous screenshots and assistant responses when the VLM backend supports message-based generation.
- Provides a single-image fallback prompt for older `generate(image, prompt)` backends.

### 2. Tool-call parsing is separated from the node

New file:

```text
gui_agent/osworld/qwen3_action_parser.py
```

Responsibilities:

- Parses `<tool_call>...</tool_call>` responses.
- Converts Qwen3 tool actions into the project’s internal action schema.
- Supports fallback raw JSON if the model omits XML tags.
- Converts `relative` Qwen coordinates from a virtual `1000x1000` screen into actual screenshot pixel coordinates.

### 3. Act-only node now uses action history and response/screenshot history

Modified file:

```text
gui_agent/nodes/act_only_osworld.py
```

The node now keeps:

- `action_history`: compact structured action records used in the prompt.
- `screenshot_history`: recent screenshot paths used to build multi-turn context.
- `response_history`: previous model responses used as assistant turns.

The node still does **not** use:

- planner state
- reviewer state
- `plan_step_idx`
- `steps`
- `override_queue`

So the structure remains a true act-only agent.

### 4. VLM interface supports message-based generation

Modified files:

```text
gui_agent/vlm/base.py
gui_agent/vlm/qwen3vl.py
gui_agent/vlm/qwen25vl.py
```

`BaseVLM` now defines `generate_messages(...)`.

`Qwen3VL` implements this directly with the processor chat template, allowing the act-only node to pass Qwen3-style multi-turn screenshot + assistant-response messages.

`Qwen25VL` also has a compatible `generate_messages(...)` implementation so older backend usage does not break.

### 5. Terminal conversion supports extra Qwen actions

Modified file:

```text
gui_agent/osworld/terminal_osworld.py
```

Added support for:

- `move` -> `pyautogui.moveTo(...)`
- `drag_to` -> `pyautogui.dragTo(...)`

### 6. Runtime config additions

Modified file:

```text
gui_agent/config.py
```

Added:

```text
COORDINATE_TYPE=relative | absolute
MAX_TOKENS=1500
TEMPERATURE=0.0
TOP_P=0.9
HISTORY_N=4
```

For Qwen3-style act-only, `COORDINATE_TYPE=relative` is the default. The prompt tells the model the screen is `1000x1000`, and the parser scales coordinates back to the actual OSWorld screenshot size.

## Why this is better than the previous act-only baseline

Previous act-only baseline:

```text
current screenshot + task -> raw JSON action
```

Patched act-only baseline:

```text
system computer-use tool schema
+ current screenshot
+ task
+ compact recent action history
+ previous screenshot/assistant response turns when supported
-> Action + tool_call
-> robust parser
-> internal action
-> OSWorld pyautogui string
```

The key improvement is that act-only is still reactive, but it is no longer memoryless. It can avoid repeating failed coordinates and can maintain short-term interaction context without becoming a plan-act agent.

## Verification

Syntax check passed with:

```bash
python -m compileall gui_agent
```

A dummy act-only node test also passed using a mock VLM response in Qwen3 `<tool_call>` format.
