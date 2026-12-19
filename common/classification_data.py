"""02〜05の分類用データ。trainで決めたラベル順をtestと推論でも使用する。"""

from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset

from common.modelnet import modelnet_names, modelnet_root
from common.point_utils import normalize_points_numpy, sample_points_numpy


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

    sample_points = staticmethod(sample_points_numpy)

    def __init__(self, root_dir, num_points=1024, class_names=None):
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


def classification_datasets(
    dataset_type, num_points, train_dir, test_dir, folder_class, modelnet_class
):
    if dataset_type == "folder":
        train = folder_class(train_dir, num_points)
        test = folder_class(test_dir, num_points, class_names=train.class_names)
    else:
        root = modelnet_root(dataset_type)
        name = str(len(modelnet_names(dataset_type)))
        train = modelnet_class(root, train=True, num_points=num_points, name=name)
        test = modelnet_class(root, train=False, num_points=num_points, name=name)
    return train, test


def classification_loaders(train, test, batch_size, num_workers):
    train_loader = DataLoader(
        train, batch_size=batch_size, num_workers=num_workers, shuffle=True,
        drop_last=len(train) >= batch_size,
    )
    test_loader = DataLoader(test, batch_size=batch_size, num_workers=num_workers)
    return train_loader, test_loader, train, test
