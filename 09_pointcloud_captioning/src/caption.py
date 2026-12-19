"""点群1件の説明文を生成する。"""

from config import OUTPUT_FILE
from caption_pipeline import generate_caption
from common.cloud_cli import cloud_parser, finish, load_analysis, load_llm, run_cli


def main() -> None:
    args = cloud_parser(__doc__, OUTPUT_FILE).parse_args()
    cloud = load_analysis(args)
    llm = load_llm(args.llm, cloud.device)
    result = generate_caption(cloud, args.top_k, llm)
    print(result["caption"])
    finish(args, cloud, result)


if __name__ == "__main__":
    run_cli(main)
