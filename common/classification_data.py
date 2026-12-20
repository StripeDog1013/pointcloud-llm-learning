"""02〜05の分類用データ。trainで決めたラベル順をtestと推論でも使用する。"""

from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset

from common.defaults import NUM_POINTS
from common.modelnet import modelnet_names, modelnet_splits
from common.point_utils import normalize_points_numpy, sample_points_numpy
from common.utils import print_header, print_subheader


def folder_classes(root_dir: str | Path) -> list[str]:
    classes = sorted(path.name for path in Path(root_dir).iterdir() if path.is_dir())
    if not classes:
        raise ValueError(f"No class folders found: {root_dir}")
    return classes


def class_names(dataset_type: str, train_dir: str | Path) -> list[str]:
    if dataset_type == "folder":
        return folder_classes(train_dir)
    return modelnet_names(dataset_type)


class PointCloudFolderDataset(Dataset):
    """クラス別のフォルダから点群を読み込む。05ではサンプリングをFPSに差し替える。"""

    def __init__(
        self, root_dir, num_points=NUM_POINTS, class_names=None, *, sample_points=sample_points_numpy
    ):
        self.sample_points = sample_points
        self.root_dir = Path(root_dir)
        self.num_points = num_points
        detected = folder_classes(root_dir)
        self.class_names = list(class_names) if class_names is not None else detected
        unknown = set(detected) - set(self.class_names)
        if unknown:
            raise ValueError(f"Unknown classes in {root_dir}: {sorted(unknown)}")

        self.class_to_idx = {name: i for i, name in enumerate(self.class_names)}
        self.samples = self._collect_samples()
        if not self.samples:
            raise RuntimeError(f"No point cloud files found: {self.root_dir}")

    def _collect_samples(self):
        from common.point_io import SUPPORTED_POINT_CLOUD_EXTENSIONS

        # 拡張子ごとの既存のサンプル順を維持する。
        return [
            (path, label)
            for name, label in self.class_to_idx.items()
            for ext in (*SUPPORTED_POINT_CLOUD_EXTENSIONS, ".off")
            for path in sorted((self.root_dir / name).glob(f"*{ext}"))
            if path.is_file()
        ]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        from common.point_io import load_points

        path, label = self.samples[index]
        points = load_points(path)
        points = self.sample_points(points, self.num_points)
        points = torch.as_tensor(normalize_points_numpy(points), dtype=torch.float32)
        return points, torch.tensor(label, dtype=torch.long)


class ClassificationData:
    """章の設定とフォルダ用のサンプリング方法を受け取る。"""

    def __init__(self, config, *, sample_points=sample_points_numpy):
        self.config = config
        self.sample_points = sample_points

    def get_class_names(self, dataset_type: str | None = None) -> list[str]:
        if dataset_type is None:
            dataset_type = self.config.DATASET_TYPE
        return class_names(dataset_type, self.config.TRAIN_DIR)

    def get_datasets(self, dataset_type: str | None = None):
        config = self.config
        if dataset_type is None:
            dataset_type = config.DATASET_TYPE
        if dataset_type == "folder":
            train = PointCloudFolderDataset(
                config.TRAIN_DIR, config.NUM_POINTS, sample_points=self.sample_points
            )
            test = PointCloudFolderDataset(
                config.TEST_DIR, config.NUM_POINTS, class_names=train.class_names,
                sample_points=self.sample_points,
            )
            return train, test
        return modelnet_splits(dataset_type, config.NUM_POINTS)

    def get_dataloaders(self, dataset_type: str | None = None):
        train, test = self.get_datasets(dataset_type)
        batch_size = self.config.BATCH_SIZE
        workers = self.config.NUM_WORKERS
        train_loader = DataLoader(
            train, batch_size=batch_size, num_workers=workers, shuffle=True,
            drop_last=len(train) >= batch_size,
        )
        test_loader = DataLoader(test, batch_size=batch_size, num_workers=workers)
        return train_loader, test_loader, train, test

    def check(self) -> None:
        print_header("Dataset Check")
        train_loader, test_loader, train, test = self.get_dataloaders()
        print_subheader("Dataset")
        print(f"Train samples : {len(train)}")
        print(f"Test samples  : {len(test)}")
        print_subheader("DataLoader")
        print(f"Train batches : {len(train_loader)}")
        print(f"Test batches  : {len(test_loader)}")
        points, labels = next(iter(train_loader))
        print_subheader("Batch")
        print(f"Points shape : {points.shape}")
        print(f"Labels shape : {labels.shape}")
        print(f"Points dtype  : {points.dtype}")
        print(f"Labels dtype  : {labels.dtype}")
