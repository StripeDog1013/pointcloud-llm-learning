"""ModelNetのクラス順とデータ配置を分類・検索・RAGで共有する。"""

from pathlib import Path

import torch
from torch.utils.data import ConcatDataset, Dataset

from common.defaults import NUM_POINTS
from common.path_utils import get_project_root
from common.point_utils import normalize_points_tensor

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


def modelnet_names(dataset_type: str) -> list[str]:
    """ラベルの解決にはメッシュの読み込みもダウンロードも不要。"""
    if dataset_type == "modelnet10":
        return MODELNET10_CLASS_NAMES.copy()
    if dataset_type == "modelnet40":
        return MODELNET40_CLASS_NAMES.copy()
    raise ValueError(f"Unsupported ModelNet dataset: {dataset_type}")


def modelnet_root(dataset_type: str) -> Path:
    size = len(modelnet_names(dataset_type))
    return get_project_root() / "02_pointnet_classification" / "data" / f"ModelNet{size}"


class ModelNetDataset(Dataset):
    """PyGのメッシュから表面をサンプルし、単位球に正規化する。"""

    def __init__(
        self,
        root_dir: str | Path,
        train: bool = True,
        num_points: int = NUM_POINTS,
        name: str = "10",
    ):
        from torch_geometric.datasets import ModelNet
        from torch_geometric.transforms import SamplePoints

        if num_points <= 0:
            raise ValueError("num_points must be positive.")
        self.root_dir = root_dir
        self.train = train
        self.num_points = num_points
        self.name = name
        self.class_names = modelnet_names(f"modelnet{name}")
        self.num_classes = len(self.class_names)
        self.dataset = ModelNet(
            root=str(root_dir), name=name, train=train, transform=SamplePoints(num_points)
        )

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        data = self.dataset[index]
        return normalize_points_tensor(data.pos.float()), data.y.squeeze().long()


class ModelNetSplit(ModelNetDataset):
    """07・08で使うsplit指定のインターフェース。"""

    def __init__(self, data_dir: str | Path, dataset_type: str, split: str, num_points: int):
        self.data_dir = Path(data_dir)
        self.dataset_type = dataset_type.lower()
        self.split = split.lower()
        if self.split not in {"train", "test"}:
            raise ValueError("split must be 'train' or 'test'.")
        name = str(len(modelnet_names(self.dataset_type)))
        super().__init__(self.data_dir, self.split == "train", num_points, name)


def modelnet_splits(
    dataset_type: str,
    num_points: int,
    *,
    train_dir: str | Path | None = None,
    test_dir: str | Path | None = None,
) -> tuple[ModelNetSplit, ModelNetSplit]:
    """指定がない場合は02のデータを使い、trainとtestを順に読み込む。"""
    if train_dir is None:
        train_dir = modelnet_root(dataset_type)
    if test_dir is None:
        test_dir = modelnet_root(dataset_type)
    return (
        ModelNetSplit(train_dir, dataset_type, "train", num_points),
        ModelNetSplit(test_dir, dataset_type, "test", num_points),
    )


def combined_modelnet(config) -> ConcatDataset:
    """07のEmbedding・08の検索に共通のデータ番号を割り当てる。"""
    splits = modelnet_splits(
        config.DATASET_TYPE, config.NUM_POINTS,
        train_dir=config.TRAIN_DIR, test_dir=config.TEST_DIR,
    )
    return ConcatDataset(splits)
