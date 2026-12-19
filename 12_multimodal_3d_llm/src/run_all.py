"""学習、保存、再読み込み、評価、推論を一括実行する。"""

import torch

from config import QUESTIONS
from common.cloud_cli import run_cli
from evaluate import evaluate
from inference import load_model, predict
from train import train, training_parser


def main() -> None:
    parser = training_parser()
    parser.description = __doc__
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--question", "-q", default=QUESTIONS[0])
    args = parser.parse_args()

    path = train(args)
    device = torch.device(args.device)
    model, dataset = load_model(path, device)
    evaluate(model, dataset, device, args.limit, args.batch_size)
    predict(model, dataset, device, args.index, args.question)


if __name__ == "__main__":
    run_cli(main)
