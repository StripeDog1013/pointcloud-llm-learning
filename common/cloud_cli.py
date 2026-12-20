"""点群と言語を扱う章のコマンドライン入出力。"""

import argparse
import json
from importlib import import_module
from pathlib import Path

import torch

from common.cloud_analysis import CloudAnalysis
from common.cloud_data import DATASETS, demo_points, read_xyz, test_points
from common.device import get_device, seed_everything
from common.path_utils import ensure_parent_directory

# 章名が数字で始まるため、08のLLMはimport_moduleで読み込む。
RAG = "08_pointcloud_rag.src"
DEFAULT_LLM = import_module(f"{RAG}.config").LLM_MODEL_NAME


def positive(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("1以上の整数を指定してください。")
    return number


def add_llm_option(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--llm", nargs="?", const=DEFAULT_LLM, metavar="MODEL",
        help=f"ローカルLLMを使用する。モデル名を省略すると {DEFAULT_LLM}",
    )


def load_llm(name: str | None, device: torch.device):
    if name:
        return import_module(f"{RAG}.llm").LocalLLM(name, device)
    return None


def evaluation_options(description: str):
    """09・10のデモ評価で使うデバイスと任意のLLMを準備する。"""
    parser = argparse.ArgumentParser(description=description)
    add_llm_option(parser)
    parser.add_argument("--device", default=get_device())
    args = parser.parse_args()
    device = torch.device(args.device)
    return device, load_llm(args.llm, device)


def cloud_parser(description: str, output: Path, *, agent: bool = False) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--dataset", choices=DATASETS, default="demo")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--index", type=int, default=0, help="デモまたはModelNet testの番号")
    source.add_argument("--file", type=Path, help="PLY / PCD / LAS / LAZ / NPY")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default=get_device(), help="cpu / cuda:0 / mps")
    parser.add_argument("--top-k", type=positive, default=3 if agent else 0, help="類似検索の件数")
    parser.add_argument("--output", type=Path, default=output, help="結果JSONの保存先")
    parser.add_argument("--visualize", action="store_true", help="入力と外接箱をOpen3Dで表示")
    add_llm_option(parser)
    return parser


def load_analysis(args: argparse.Namespace) -> CloudAnalysis:
    seed_everything(args.seed)
    if args.file:
        xyz = read_xyz(args.file)
    elif args.dataset == "demo":
        xyz = demo_points(args.index, args.seed)
    else:
        xyz = test_points(args.dataset, args.index)
    return CloudAnalysis(xyz, args.dataset, torch.device(args.device))


def answer_messages(task: str, evidence: dict) -> list[dict]:
    """入力ファイル名・データセット番号・正解ラベルはプロンプトに含めない。"""
    return [
        {"role": "system", "content": (
            "点群の解析結果だけを根拠に、日本語で簡潔に答えてください。"
            "extentはXYZ各軸の長さ、centroidは重心、countは点数です。"
            "分類候補と近傍は推定です。単位、色、材質など不明な情報は断定しないでください。"
        )},
        {"role": "user", "content": f"解析結果\n{json.dumps(evidence, ensure_ascii=False)}\n{task}"},
    ]


def save_result(path: Path, data: dict) -> None:
    text = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)
    ensure_parent_directory(path).write_text(text + "\n", encoding="utf-8")
    print(f"保存先  {path}")


def finish(args: argparse.Namespace, cloud: CloudAnalysis, result: dict) -> None:
    source = {"file": str(args.file)} if args.file else {"index": args.index}
    save_result(args.output, {
        "dataset": args.dataset, **source, "seed": args.seed, "llm": args.llm, **result,
    })
    if args.visualize:
        from common.visualize_utils import points_to_point_cloud, visualize

        points = points_to_point_cloud(cloud.xyz)
        points.paint_uniform_color([0.2, 0.45, 0.8])
        box = points.get_axis_aligned_bounding_box()
        box.color = (0.9, 0.3, 0.1)
        visualize([points, box], "Point Cloud & AABB")


def add_questions(parser: argparse.ArgumentParser, default: str) -> None:
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--question", "-q", default=default)
    mode.add_argument("--interactive", action="store_true", help="同じ点群に繰り返し質問する")


def questions(args: argparse.Namespace):
    if not args.interactive:
        if not args.question.strip():
            raise ValueError("質問を入力してください。")
        yield args.question.strip()
        return
    while True:
        try:
            text = input("質問（qで終了）> ").strip()
        except EOFError:
            return
        if text.lower() in {"q", "quit", "exit"}:
            return
        if text:
            yield text


def run_cli(main) -> None:
    try:
        main()
    except (OSError, ValueError, IndexError) as error:
        raise SystemExit(f"エラー  {error}") from error
