"""分類タスクのデータセットとDataLoaderを生成する。"""

from config import BATCH_SIZE, DATASET_TYPE, NUM_POINTS, NUM_WORKERS, TEST_DIR, TRAIN_DIR
from folder_dataset import PointCloudFolderDataset
from modelnet_dataset import ModelNetDataset

from common.classification_data import classification_datasets, classification_loaders, class_names
from common.utils import print_header, print_subheader


def get_class_names(dataset_type: str = DATASET_TYPE) -> list[str]:
    return class_names(dataset_type, TRAIN_DIR)


def get_datasets(dataset_type: str = DATASET_TYPE):
    return classification_datasets(
        dataset_type, NUM_POINTS, TRAIN_DIR, TEST_DIR, PointCloudFolderDataset, ModelNetDataset
    )


def get_dataloaders(dataset_type: str = DATASET_TYPE):
    train, test = get_datasets(dataset_type)
    return classification_loaders(train, test, BATCH_SIZE, NUM_WORKERS)


def main():
    print_header("Dataset Check")

    train_loader, test_loader, train_dataset, test_dataset = get_dataloaders(
        dataset_type=DATASET_TYPE
    )

    print_subheader("Dataset")
    print(f"Train samples : {len(train_dataset)}")
    print(f"Test samples  : {len(test_dataset)}")

    print_subheader("DataLoader")
    print(f"Train batches : {len(train_loader)}")
    print(f"Test batches  : {len(test_loader)}")

    points, labels = next(iter(train_loader))

    print_subheader("Batch")
    print(f"Points shape : {points.shape}")
    print(f"Labels shape : {labels.shape}")
    print(f"Points dtype  : {points.dtype}")
    print(f"Labels dtype  : {labels.dtype}")


if __name__ == "__main__":
    main()
