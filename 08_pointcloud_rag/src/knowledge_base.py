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


MODELNET10_CLASS_NAMES = [
    "bathtub",
    "bed",
    "chair",
    "desk",
    "dresser",
    "monitor",
    "night_stand",
    "sofa",
    "table",
    "toilet",
]


MODELNET40_CLASS_NAMES = [
    "airplane",
    "bathtub",
    "bed",
    "bench",
    "bookshelf",
    "bottle",
    "bowl",
    "car",
    "chair",
    "cone",
    "cup",
    "curtain",
    "desk",
    "door",
    "dresser",
    "flower_pot",
    "glass_box",
    "guitar",
    "keyboard",
    "lamp",
    "laptop",
    "mantel",
    "monitor",
    "night_stand",
    "person",
    "piano",
    "plant",
    "radio",
    "range_hood",
    "sink",
    "sofa",
    "stairs",
    "stool",
    "table",
    "tent",
    "toilet",
    "tv_stand",
    "vase",
    "wardrobe",
    "xbox",
]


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

        self.class_names = (
            self._get_class_names()
        )

        self.entries = (
            self._load_knowledge()
        )

        self._validate()

    def _get_class_names(
        self,
    ) -> list[str]:
        """
        Datasetに対応するクラス名一覧を返す。
        """
        if self.dataset_type == "modelnet10":
            return MODELNET10_CLASS_NAMES

        if self.dataset_type == "modelnet40":
            return MODELNET40_CLASS_NAMES

        raise ValueError(
            "Unsupported dataset type: "
            f"{self.dataset_type}"
        )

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

        if class_name not in self.entries:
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