"""入力した点群について質問に答える。"""

from config import DEFAULT_QUESTION, OUTPUT_FILE
from common.cloud_cli import (
    add_questions, cloud_parser, finish, load_analysis, load_llm, questions, run_cli,
)
from vqa_pipeline import ask


def main() -> None:
    parser = cloud_parser(__doc__, OUTPUT_FILE)
    add_questions(parser, DEFAULT_QUESTION)
    args = parser.parse_args()
    cloud = load_analysis(args)
    llm = load_llm(args.llm, cloud.device)

    history = []
    for question in questions(args):
        result = ask(cloud, question, args.top_k, llm)
        print(result["answer"])
        history.append(result)
    if history:
        finish(args, cloud, {"history": history})


if __name__ == "__main__":
    run_cli(main)
