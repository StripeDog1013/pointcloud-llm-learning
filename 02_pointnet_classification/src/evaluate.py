"""学習済みPointNet分類モデルの評価。"""

import torch.nn as nn

from config import CHECKPOINT_DIR, CHECKPOINT_NAME, CUDA_ID, DATASET_TYPE, NUM_CLASSES
from dataset import get_dataloaders
from model import PointNetClassifier, feature_transform_regularizer
from common.classification import checkpoint_for_read, evaluate_classifier
from common.device import get_device, print_device_info
from common.run_utils import timer
from common.train_utils import load_checkpoint
from common.utils import print_header, print_subheader


REGULARIZATION_WEIGHT = 0.001


def evaluate(model, dataloader, criterion, device):
    def regularization(output):
        _, _, transform = output
        return REGULARIZATION_WEIGHT * feature_transform_regularizer(transform)

    return evaluate_classifier(model, dataloader, criterion, device, regularization)


@timer
def main():
    print_header("Evaluate PointNet Classification")

    device = get_device(cuda_id=CUDA_ID)
    print_device_info(cuda_id=CUDA_ID)

    print_subheader("Create DataLoader")
    _, test_loader, _, test_dataset = get_dataloaders(
        dataset_type=DATASET_TYPE
    )

    print(f"Test samples : {len(test_dataset)}")

    print_subheader("Load Model")
    model = PointNetClassifier(
        num_classes=NUM_CLASSES,
        use_feature_transform=True,
    ).to(device)

    checkpoint_path = checkpoint_for_read(CHECKPOINT_DIR, CHECKPOINT_NAME)

    checkpoint = load_checkpoint(
        model=model,
        optimizer=None,
        file_path=checkpoint_path,
    )

    print(f"Loaded checkpoint : {checkpoint_path}")
    print(f"Checkpoint epoch  : {checkpoint.get('epoch', 'N/A')}")
    print(f"Checkpoint loss   : {checkpoint.get('loss', float('nan')):.4f}")

    criterion = nn.CrossEntropyLoss()

    print_subheader("Evaluate")
    test_loss, test_accuracy = evaluate(
        model=model,
        dataloader=test_loader,
        criterion=criterion,
        device=device,
    )

    print(f"Test loss     : {test_loss:.4f}")
    print(f"Test accuracy : {test_accuracy:.4f}")


if __name__ == "__main__":
    main()
