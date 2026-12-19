"""チェックポイントを復元し、点群と質問だけから回答を生成する。"""

import argparse
from pathlib import Path

import torch

from config import CHECKPOINT_DIR, DEMO_POINTS, OUTPUT_DIR, QUESTIONS
from common.cloud_cli import run_cli, save_result
from common.cloud_data import encode_pointnet, read_xyz
from common.device import get_device
from common.point_utils import normalize_points_numpy, sample_points_numpy
from common.train_utils import seed_everything
from dataset import create_split
from model import PointLanguageModel


def checkpoint_parser(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT_DIR / "demo_tiny.pt")
    parser.add_argument("--device", default=get_device())
    return parser


def load_model(path: Path, device: torch.device) -> tuple[PointLanguageModel, str]:
    if not path.is_file():
        raise FileNotFoundError(f"先にtrain.pyを実行してください。{path}")
    saved = torch.load(path, map_location="cpu", weights_only=True)
    seed_everything(saved["seed"])
    dataset = saved["dataset"]
    model = PointLanguageModel(dataset, saved["llm"], device)
    # 外部LLMの重みは再取得し、それ以外の全学習パラメータがあることを確認する。
    state = saved["model_state_dict"]
    expected = {name for name, p in model.named_parameters() if p.requires_grad}
    if set(state) != expected:
        raise ValueError("チェックポイントのパラメータ名が一致しません。")
    model.load_state_dict(state, strict=not model.frozen)
    return model.eval(), dataset


def predict(model, dataset, device, index=0, question=QUESTIONS[0], file=None) -> dict:
    if file:
        xyz = read_xyz(file)
        if dataset == "demo":
            data = normalize_points_numpy(sample_points_numpy(xyz, DEMO_POINTS))
        else:
            data, _ = encode_pointnet(xyz, dataset, device)
        inputs = torch.tensor(data, dtype=torch.float32).unsqueeze(0)
        source = {"file": str(file)}
    else:
        features, _ = create_split(dataset, train=False)
        if not 0 <= index < len(features):
            raise ValueError(f"testのindexは0〜{len(features) - 1}です。")
        inputs = features[index:index + 1]
        source = {"index": index}
    answer = model.generate(inputs.to(device), question)[0]
    print(question, answer)
    result = {"dataset": dataset, **source, "question": question, "answer": answer}
    save_result(OUTPUT_DIR / "prediction.json", result)
    return result


def main() -> None:
    parser = checkpoint_parser(__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--index", type=int, default=0)
    source.add_argument("--file", type=Path)
    parser.add_argument("--question", "-q", default=QUESTIONS[0])
    args = parser.parse_args()
    device = torch.device(args.device)
    model, dataset = load_model(args.checkpoint, device)
    predict(model, dataset, device, args.index, args.question, args.file)


if __name__ == "__main__":
    run_cli(main)
