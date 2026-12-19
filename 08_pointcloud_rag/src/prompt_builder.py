"""
prompt_builder.py

FAISS検索結果とKnowledge Baseを利用して、
LLMへ渡すRAGプロンプトを構築する。
"""

from dataclasses import dataclass

from config import (
    INCLUDE_SEARCH_SCORE,
    SYSTEM_PROMPT,
)
from knowledge_base import (
    KnowledgeBase,
    KnowledgeEntry,
)
from retriever import RetrievalResult


@dataclass
class RetrievedKnowledge:
    """
    Retrieval結果とKnowledge Base情報を統合したデータ。
    """

    rank: int
    dataset_index: int
    label: int
    score: float
    name: str
    description: str
    metric: str = "squared_l2"


def build_retrieved_knowledge(
    results: list[RetrievalResult],
    knowledge_base: KnowledgeBase,
) -> list[RetrievedKnowledge]:
    """
    RetrievalResultへKnowledge Baseの説明を付加する。

    Parameters
    ----------
    results:
        FAISS検索結果。

    knowledge_base:
        ModelNet Knowledge Base。

    Returns
    -------
    list[RetrievedKnowledge]
    """
    retrieved_knowledge = []

    for result in results:
        entry: KnowledgeEntry = (
            knowledge_base.get_by_label(
                result.label
            )
        )

        knowledge = RetrievedKnowledge(
            rank=result.rank,
            dataset_index=result.dataset_index,
            label=result.label,
            score=result.score,
            name=entry.name,
            description=entry.description,
            metric=result.metric,
        )

        retrieved_knowledge.append(
            knowledge
        )

    return retrieved_knowledge


def build_context(
    retrieved_knowledge: list[RetrievedKnowledge],
    include_score: bool = INCLUDE_SEARCH_SCORE,
) -> str:
    """
    Retrieval結果からLLM用Contextを生成する。
    """
    if not retrieved_knowledge:
        return (
            "No relevant point-cloud information "
            "was retrieved."
        )

    context_blocks = []

    for knowledge in retrieved_knowledge:
        lines = [
            f"Rank: {knowledge.rank}",
            f"Class: {knowledge.name}",
            f"Label: {knowledge.label}",
            f"Description: {knowledge.description}",
        ]

        if include_score:
            measure = (
                "Inner product (higher is closer)"
                if knowledge.metric == "inner_product"
                else "Squared L2 distance (lower is closer)"
            )
            lines.append(f"{measure}: {knowledge.score:.6f}")

        context_blocks.append(
            "\n".join(lines)
        )

    return "\n\n".join(
        context_blocks
    )


def build_user_prompt(
    question: str,
    retrieved_knowledge: list[RetrievedKnowledge],
) -> str:
    """
    ユーザー質問と検索結果をまとめたPromptを生成する。
    """
    question = question.strip()

    if not question:
        raise ValueError(
            "question must not be empty."
        )

    context = build_context(
        retrieved_knowledge
    )

    prompt = f"""
以下は入力された3次元点群に類似する点群の検索結果です。

【検索結果】
{context}

【ユーザーの質問】
{question}

検索結果と説明文を根拠に回答してください。

回答時の注意:
- 類似点群の傾向を重視する
- 検索結果だけでは判断できない内容は断定しない
- 必要に応じて複数候補を示す
- 簡潔に回答する
""".strip()

    return prompt


def build_messages(
    question: str,
    retrieved_knowledge: list[RetrievedKnowledge],
) -> list[dict[str, str]]:
    """
    Hugging Face Chat Template向けmessagesを生成する。

    Returns
    -------
    list[dict[str, str]]

    Example
    -------
    [
        {
            "role": "system",
            "content": "..."
        },
        {
            "role": "user",
            "content": "..."
        }
    ]
    """
    user_prompt = build_user_prompt(
        question=question,
        retrieved_knowledge=retrieved_knowledge,
    )

    messages = [
        {
            "role": "system",
            "content": SYSTEM_PROMPT,
        },
        {
            "role": "user",
            "content": user_prompt,
        },
    ]

    return messages


def print_retrieved_knowledge(
    retrieved_knowledge: list[RetrievedKnowledge],
) -> None:
    """
    Retrieval結果を簡易表示する。
    """
    print("=" * 70)
    print("Retrieved Knowledge")
    print("=" * 70)

    for knowledge in retrieved_knowledge:
        print(
            f"Rank {knowledge.rank:2d} | "
            f"Class={knowledge.name:15s} | "
            f"Label={knowledge.label:2d} | "
            f"Score={knowledge.score:.6f}"
        )


def main() -> None:
    """
    Prompt Builder単体の動作確認。
    """
    knowledge_base = KnowledgeBase()

    chair = knowledge_base.get_by_name("chair").label
    sofa = knowledge_base.get_by_name("sofa").label
    dummy_results = [
        RetrievalResult(
            rank=1,
            faiss_index=100,
            dataset_index=100,
            label=chair,
            score=0.05,
        ),
        RetrievalResult(
            rank=2,
            faiss_index=200,
            dataset_index=200,
            label=chair,
            score=0.09,
        ),
        RetrievalResult(
            rank=3,
            faiss_index=300,
            dataset_index=300,
            label=sofa,
            score=0.26,
        ),
    ]

    retrieved_knowledge = (
        build_retrieved_knowledge(
            results=dummy_results,
            knowledge_base=knowledge_base,
        )
    )

    print_retrieved_knowledge(
        retrieved_knowledge
    )

    print()

    messages = build_messages(
        question="この点群は何を表していると思いますか？",
        retrieved_knowledge=retrieved_knowledge,
    )

    print("=" * 70)
    print("System Prompt")
    print("=" * 70)
    print(
        messages[0]["content"]
    )

    print()

    print("=" * 70)
    print("User Prompt")
    print("=" * 70)
    print(
        messages[1]["content"]
    )


if __name__ == "__main__":
    main()
