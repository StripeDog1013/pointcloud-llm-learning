"""質問の対象と点群の解析結果を対応付け、回答と根拠を返す。"""

from common.cloud_analysis import (
    CloudAnalysis,
    describe_geometry,
    describe_neighbors,
    describe_shape,
    question_fields,
)
from common.cloud_cli import answer_messages


def ask(cloud: CloudAnalysis, question: str, top_k: int = 0, llm=None) -> dict:
    fields = question_fields(question)
    evidence = {"geometry": cloud.geometry}
    if "prediction" in fields or llm:
        evidence["prediction"] = cloud.prediction
    if top_k or "neighbors" in fields:
        evidence["neighbors"] = cloud.search(top_k or 3)

    if llm:
        answer = llm.generate(answer_messages(question, evidence))
    else:
        answer = describe_geometry(cloud.geometry, fields)
        if "prediction" in fields:
            answer += describe_shape(evidence["prediction"])
        if "neighbors" in fields:
            answer += describe_neighbors(evidence["neighbors"])
        if not answer:
            answer = "この質問には点群の解析結果から回答できません。"
    return {"question": question, "answer": answer, "fields": fields, "evidence": evidence}
