from __future__ import annotations

from typing import Any, Dict, List


def _collect_urls(obj: Any) -> List[str]:
    urls: List[str] = []

    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in ["url", "urls_to_open"] and isinstance(v, str):
                urls.append(v)
            elif k == "urls_to_open" and isinstance(v, list):
                urls.extend([x for x in v if isinstance(x, str)])
            else:
                urls.extend(_collect_urls(v))

    elif isinstance(obj, list):
        for item in obj:
            urls.extend(_collect_urls(item))

    return urls


def extract_osworld_task_context(task_config: Dict[str, Any] | None) -> Dict[str, Any]:
    if not isinstance(task_config, dict):
        return {
            "instruction": "",
            "initial_urls": [],
            "expected_urls": [],
            "evaluator_summary": "",
        }

    instruction = task_config.get("instruction", "")

    config = task_config.get("config", [])
    evaluator = task_config.get("evaluator", {})

    initial_urls = _collect_urls(config)

    expected = evaluator.get("expected", [])
    expected_urls = _collect_urls(expected)

    evaluator_funcs = evaluator.get("func", [])
    evaluator_conj = evaluator.get("conj", "")

    evaluator_summary_lines = []

    if expected_urls:
        evaluator_summary_lines.append(
            "The OSWorld evaluator checks whether the active browser tab reaches one of these target URLs:"
        )
        for url in expected_urls:
            evaluator_summary_lines.append(f"- {url}")

    if evaluator_funcs:
        evaluator_summary_lines.append(f"Evaluator functions: {evaluator_funcs}")

    if evaluator_conj:
        evaluator_summary_lines.append(f"Evaluator conjunction: {evaluator_conj}")

    if initial_urls:
        evaluator_summary_lines.append("Initial opened URLs:")
        for url in initial_urls:
            evaluator_summary_lines.append(f"- {url}")

    return {
        "instruction": instruction,
        "initial_urls": initial_urls,
        "expected_urls": expected_urls,
        "evaluator_summary": "\n".join(evaluator_summary_lines),
    }
