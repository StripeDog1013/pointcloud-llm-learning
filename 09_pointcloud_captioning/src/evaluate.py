"""合成点群3種類をまとめて処理し、説明文の形状名と点数の記載を点検する。"""

from config import SECTION
from caption_pipeline import generate_caption
from common.cloud_analysis import CloudAnalysis
from common.cloud_cli import evaluation_options, run_cli, save_result
from common.cloud_data import DEMO_NAMES, demo_points


def main() -> None:
    device, llm = evaluation_options(__doc__)
    rows = []
    for label, name in enumerate(DEMO_NAMES):
        cloud = CloudAnalysis(demo_points(label, 42), "demo", device)
        result = generate_caption(cloud, llm=llm)
        caption = result["caption"]
        print(caption)
        rows.append({
            **result, "expected": name,
            "mentions_name": name in caption,
            "mentions_count": str(len(cloud.xyz)) in caption.replace(",", ""),
        })
    rates = {key: sum(row[key] for row in rows) / len(rows)
             for key in ("mentions_name", "mentions_count")}
    print(rates)
    save_result(SECTION / "outputs/evaluation.json", {"rates": rates, "samples": rows})


if __name__ == "__main__":
    run_cli(main)
