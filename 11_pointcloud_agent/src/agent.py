"""質問と観測結果から次のツールを選ぶ、回数制限付きのエージェント。"""

import json

from config import MAX_STEPS
from cloud_tools import DESCRIPTIONS
from common.cloud_analysis import (
    GEOMETRY_FIELDS, describe_geometry, describe_neighbors, describe_shape, question_fields,
)
from common.cloud_cli import answer_messages


def rule_plan(question: str, observations: dict) -> list[str]:
    fields = set(question_fields(question))
    actions = []
    if fields & GEOMETRY_FIELDS:
        actions.append("measure")
    if "prediction" in fields:
        actions.append("classify")
    if "neighbors" in fields or observations.get("classify", {}).get("name") == "不明":
        actions.append("search")
    if any(word in question.lower() for word in ("間引", "ボクセル", "削減", "ダウンサンプ", "voxel")):
        actions.append("downsample")
    return [action for action in actions if action not in observations]


def choose_tool(llm, question: str, observations: dict, available: dict) -> str | None:
    """LLMからは登録済みのツール名かfinishだけを受け付ける。"""
    messages = [
        {"role": "system", "content": (
            '質問に答えるために次のツールを1個選び、{"tool": "ツール名"} のJSONだけを返す。'
            '根拠が十分なら {"tool": "finish"} を返す。'
        )},
        {"role": "user", "content": json.dumps({
            "question": question, "available": available, "observations": observations,
        }, ensure_ascii=False)},
    ]
    response = llm.generate(messages, max_new_tokens=48)
    try:
        choice = json.loads(response)
    except json.JSONDecodeError:
        return None
    if not isinstance(choice, dict) or set(choice) != {"tool"}:
        return None
    tool = choice["tool"]
    if isinstance(tool, str) and (tool in available or (tool == "finish" and observations)):
        return tool
    return None


def summarize(question: str, observations: dict) -> str:
    parts = []
    for name, result in observations.items():
        if name == "measure":
            parts.append(describe_geometry(result, question_fields(question)))
        elif name == "classify":
            parts.append(describe_shape(result))
        elif name == "search":
            parts.append(describe_neighbors(result))
        elif name == "downsample":
            parts.append(
                f"ボクセル幅{result['voxel_size']}で間引くと"
                f"{result['before']}点から{result['after']}点になります。"
            )
    return "".join(parts) or "この質問に対応する解析ツールがありません。"


def run_agent(question: str, tools: dict, llm=None, max_steps: int = MAX_STEPS) -> dict:
    observations = {}
    trace = []
    stop = "max_steps"
    for _ in range(max_steps):
        available = {name: DESCRIPTIONS[name] for name in tools if name not in observations}
        if not available:
            stop = "all_tools_used"
            break

        action = choose_tool(llm, question, observations, available) if llm else None
        planner = "llm" if action else ("fallback" if llm else "rules")
        if action is None:
            plan = rule_plan(question, observations)
            action = plan[0] if plan else "finish"
        if action == "finish":
            stop = "finish"
            break

        observations[action] = tools[action]()
        trace.append({"planner": planner, "tool": action, "observation": observations[action]})

    if llm and observations:
        answer = llm.generate(answer_messages(question, observations))
    else:
        answer = summarize(question, observations)
    return {"question": question, "trace": trace, "stop": stop, "answer": answer}
