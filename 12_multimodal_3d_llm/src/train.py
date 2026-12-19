"""点群と教師文から点群投影層と言語モデルを学習する。"""

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from config import BATCH_SIZE, CHECKPOINT_DIR, EPOCHS, LEARNING_RATE, LOG_DIR, SEED
from common.cloud_cli import add_llm_option, positive, run_cli, save_result
from common.cloud_data import DATASETS
from common.device import get_device
from common.path_utils import ensure_parent_directory
from common.train_utils import seed_everything
from dataset import PointTextDataset
from model import PointLanguageModel


def training_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS, default="demo")
    parser.add_argument("--epochs", type=positive, default=EPOCHS)
    parser.add_argument("--batch-size", type=positive)
    parser.add_argument("--lr", type=float, default=LEARNING_RATE)
    parser.add_argument("--limit", type=positive, help="訓練用の点群数を制限する")
    parser.add_argument("--device", default=get_device())
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--checkpoint", type=Path)
    add_llm_option(parser)
    return parser


def train(args: argparse.Namespace) -> Path:
    seed_everything(args.seed)
    device = torch.device(args.device)
    batch_size = args.batch_size or (2 if args.llm else BATCH_SIZE)
    kind = "adapter" if args.llm else "tiny"
    path = args.checkpoint or CHECKPOINT_DIR / f"{args.dataset}_{kind}.pt"

    model = PointLanguageModel(args.dataset, args.llm, device)
    dataset = PointTextDataset(args.dataset, model.codec, args.limit)
    loader = DataLoader(dataset, batch_size, shuffle=True, collate_fn=dataset.collate)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr)
    print(f"device={device}  教師ペア={len(dataset)}  学習パラメータ={sum(p.numel() for p in params):,}")

    model.train()
    if model.frozen:
        model.decoder.eval()
    history = []
    for epoch in range(1, args.epochs + 1):
        total_loss = 0.0
        tokens = 0
        for batch in loader:
            inputs, ids, labels = (x.to(device) for x in batch)
            optimizer.zero_grad(set_to_none=True)
            loss = model(inputs, ids, labels)
            if not torch.isfinite(loss):
                raise ValueError("損失が有限値ではありません。学習率を確認してください。")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            count = (labels != -100).sum().item()
            tokens += count
            total_loss += loss.item() * count
        history.append(total_loss / tokens)
        print(f"Epoch {epoch:02d}/{args.epochs}  loss={history[-1]:.4f}")

    metadata = {
        "dataset": args.dataset, "llm": args.llm, "seed": args.seed,
        "epochs": args.epochs, "batch_size": batch_size, "lr": args.lr, "limit": args.limit,
    }
    torch.save({**metadata, "model_state_dict": model.trainable_state()}, ensure_parent_directory(path))
    print(f"チェックポイント  {path}")
    save_result(LOG_DIR / f"{path.stem}.json", {**metadata, "loss": history})
    return path


def main() -> None:
    train(training_parser().parse_args())


if __name__ == "__main__":
    run_cli(main)
