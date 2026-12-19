"""解析結果から、根拠を記録したキャプションを作る。"""

from config import TASK
from common.cloud_analysis import CloudAnalysis, describe_neighbors, describe_shape, format_xyz
from common.cloud_cli import answer_messages


def generate_caption(cloud: CloudAnalysis, top_k: int = 0, llm=None) -> dict:
    geometry = cloud.geometry
    evidence = {"geometry": geometry, "prediction": cloud.prediction}
    if top_k:
        evidence["neighbors"] = cloud.search(top_k)

    if llm is None:
        caption = (
            f"{geometry['count']}点からなる点群です。"
            f"{describe_shape(cloud.prediction)}"
            f"外接箱の各軸の長さは{format_xyz(geometry['extent'])}です。"
        )
        if top_k:
            caption += "類似点群は" + describe_neighbors(evidence["neighbors"])
    else:
        caption = llm.generate(answer_messages(TASK, evidence))
    return {"caption": caption, "evidence": evidence}
