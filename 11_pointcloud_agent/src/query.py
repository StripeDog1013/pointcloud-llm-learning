"""点群の解析ツールを組み合わせて質問に答える。"""

from config import DEFAULT_QUESTION, MAX_STEPS, OUTPUT_FILE, VOXEL_SIZE
from agent import run_agent
from cloud_tools import build_tools
from common.cloud_cli import (
    add_questions, cloud_parser, finish, load_analysis, load_llm, positive, questions, run_cli,
)


def main() -> None:
    parser = cloud_parser(__doc__, OUTPUT_FILE, agent=True)
    add_questions(parser, DEFAULT_QUESTION)
    parser.add_argument("--voxel-size", type=float, default=VOXEL_SIZE)
    parser.add_argument("--max-steps", type=positive, default=MAX_STEPS)
    args = parser.parse_args()

    cloud = load_analysis(args)
    tools = build_tools(cloud, args.top_k, args.voxel_size)
    llm = load_llm(args.llm, cloud.device)
    history = []
    for question in questions(args):
        result = run_agent(question, tools, llm, args.max_steps)
        for step, event in enumerate(result["trace"], start=1):
            print(f"[{step}] {event['tool']} ({event['planner']})")
        print(result["answer"])
        if result["stop"] == "max_steps":
            print("ツール実行回数の上限に達しました。")
        history.append(result)
    if history:
        finish(args, cloud, {"history": history})


if __name__ == "__main__":
    run_cli(main)
