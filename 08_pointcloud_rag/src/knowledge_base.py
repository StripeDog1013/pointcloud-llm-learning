"""
knowledge_base.py

ModelNetのラベルIDから、
クラス名・説明文などの知識を取得する。
"""

from dataclasses import dataclass
import json
from pathlib import Path

from config import (
    DATASET_TYPE,
    KNOWLEDGE_FILE,
)
from common.modelnet import modelnet_names


@dataclass
class KnowledgeEntry:
    """
    1クラス分の知識。
    """

    label: int
    name: str
    description: str


class KnowledgeBase:
    """
    ModelNet用Knowledge Base。
    """

    def __init__(
        self,
        knowledge_file: str | Path = KNOWLEDGE_FILE,
        dataset_type: str = DATASET_TYPE,
    ) -> None:
        self.knowledge_file = Path(
            knowledge_file
        )

        self.dataset_type = (
            dataset_type.lower()
        )

        self.class_names = modelnet_names(self.dataset_type)

        self.entries = (
            self._load_knowledge()
        )

        self._validate()

    def _load_knowledge(
        self,
    ) -> dict[str, dict]:
        """
        JSON Knowledge Baseを読み込む。
        """
        if not self.knowledge_file.exists():
            raise FileNotFoundError(
                "Knowledge file not found: "
                f"{self.knowledge_file}"
            )

        with self.knowledge_file.open(
            "r",
            encoding="utf-8",
        ) as file:
            data = json.load(
                file
            )

        if not isinstance(
            data,
            dict,
        ):
            raise TypeError(
                "Knowledge Base must be "
                "a JSON object."
            )

        return data

    def _validate(
        self,
    ) -> None:
        """
        Knowledge Baseの内容を検証する。
        """
        for class_name in self.class_names:
            if class_name not in self.entries:
                raise KeyError(
                    "Knowledge Baseにクラスがありません: "
                    f"{class_name}"
                )

            entry = self.entries[
                class_name
            ]

            if "description" not in entry:
                raise KeyError(
                    "descriptionがありません: "
                    f"{class_name}"
                )

    def get_by_label(
        self,
        label: int,
    ) -> KnowledgeEntry:
        """
        ラベルIDから知識を取得する。
        """
        if not (
            0 <= label < len(
                self.class_names
            )
        ):
            raise IndexError(
                "Label out of range: "
                f"{label}"
            )

        class_name = self.class_names[
            label
        ]

        entry = self.entries[
            class_name
        ]

        return KnowledgeEntry(
            label=label,
            name=class_name,
            description=entry[
                "description"
            ],
        )

    def get_by_name(
        self,
        class_name: str,
    ) -> KnowledgeEntry:
        """
        クラス名から知識を取得する。
        """
        class_name = (
            class_name.lower()
        )

        if class_name not in self.class_names:
            raise KeyError(
                "Unknown class name: "
                f"{class_name}"
            )

        label = self.class_names.index(
            class_name
        )

        entry = self.entries[
            class_name
        ]

        return KnowledgeEntry(
            label=label,
            name=class_name,
            description=entry[
                "description"
            ],
        )


def main() -> None:
    """
    Knowledge Base単体の確認。
    """
    knowledge_base = KnowledgeBase()

    entry = knowledge_base.get_by_label(
        0
    )

    print("=" * 70)
    print("Knowledge Base")
    print("=" * 70)
    print(f"Label       : {entry.label}")
    print(f"Name        : {entry.name}")
    print(f"Description : {entry.description}")


if __name__ == "__main__":
    main()
