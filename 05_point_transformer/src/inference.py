"""学習済みPoint Transformerで1つの点群ファイルを分類する。"""

from functools import partial
from pathlib import Path

import torch

import config
from dataset import get_class_names
from model import PointTransformerClassifier
from common.classification import inference_args, preprocess_points as prepare_input
from common.device import get_device, print_device_info
from common.point_io import load_off_points, load_points
from common.run_utils import timer
from common.train_utils import load_checkpoint
from common.utils import print_header

preprocess_points = partial(prepare_input, num_points=config.NUM_POINTS)


def parse_args():
    return inference_args(config)


@timer
def main():
    print_header("Point Transformer Inference")
    args = parse_args()
    device = get_device(config.CUDA_ID)
    print_device_info(config.CUDA_ID)

    # ModelNetのクラス名はメッシュを読み込まずに取得できる。
    names = get_class_names(args.dataset_type)
    points = preprocess_points(load_points(args.input)).to(device)
    print(f"Input : {args.input}")
    print(f"Input tensor shape : {points.shape}")

    model = PointTransformerClassifier(num_classes=len(names)).to(device)
    checkpoint = load_checkpoint(model, None, Path(args.checkpoint), map_location=device)
    print(f"Checkpoint : {args.checkpoint}")
    print(f"Epoch      : {checkpoint.get('epoch', 'N/A')}")

    model.eval()
    with torch.no_grad():
        logits = model(points)
        confidence, predicted = logits.softmax(dim=1).max(dim=1)

    print(f"Predicted class : {names[predicted.item()]}")
    print(f"Class index     : {predicted.item()}")
    print(f"Confidence      : {confidence.item():.4f}")


if __name__ == "__main__":
    main()
