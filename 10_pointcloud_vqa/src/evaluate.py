"""デモ点群の質問と期待する語句を使った簡易評価。"""

from config import SECTION
from common.cloud_analysis import CloudAnalysis
from common.cloud_cli import evaluation_options, run_cli, save_result
from common.cloud_data import demo_points
from vqa_pipeline import ask


CASES = [
    (0, "この点群の形状は？", "球"),
    (1, "何点ありますか？", "1024"),
    (1, "最も長い軸は？", "X"),
    (2, "最も長い軸は？", "Z"),
    (2, "形状を教えてください。", "円柱"),
    (0, "材質は何ですか？", "回答できません"),
]


def main() -> None:
    device, llm = evaluation_options(__doc__)
    rows = []
    for index, question, expected in CASES:
        cloud = CloudAnalysis(demo_points(index, 42), "demo", device)
        result = ask(cloud, question, llm=llm)
        matched = expected in result["answer"].replace(",", "")
        print(index, question, result["answer"], "OK" if matched else "NG")
        rows.append({**result, "index": index, "expected": expected, "matched": matched})
    rate = sum(row["matched"] for row in rows) / len(rows)
    print(f"期待語句の一致率  {rate:.1%}")
    save_result(SECTION / "outputs/evaluation.json", {"match_rate": rate, "samples": rows})


if __name__ == "__main__":
    run_cli(main)
