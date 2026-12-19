"""教師文を入力せずに生成し、testで質問別の完全一致率を測る。"""

import torch

from config import OUTPUT_DIR, QUESTIONS
from common.cloud_cli import positive, run_cli, save_result
from common.cloud_data import class_names
from dataset import create_split, target_text
from inference import checkpoint_parser, load_model


def evaluate(model, dataset, device, limit=None, batch_size=None) -> dict:
    inputs, labels = create_split(dataset, train=False, limit=limit)
    names = class_names(dataset)
    scores = {}
    rows = []
    for question in QUESTIONS:
        predictions = []
        for batch in inputs.split(batch_size or (2 if model.frozen else 32)):
            predictions.extend(model.generate(batch.to(device), question))

        correct = 0
        for label, answer in zip(labels, predictions, strict=True):
            reference = target_text(names[label], question)
            correct += int(answer == reference)
            rows.append({"question": question, "answer": answer, "reference": reference})
        scores[question] = correct / len(labels)
        print(f"{question}  {correct}/{len(labels)}  完全一致率 {scores[question]:.1%}")
    result = {"dataset": dataset, "exact_match": scores, "samples": rows}
    save_result(OUTPUT_DIR / "evaluation.json", result)
    return result


def main() -> None:
    parser = checkpoint_parser(__doc__)
    parser.add_argument("--limit", type=positive, help="評価する点群数")
    parser.add_argument("--batch-size", type=positive)
    args = parser.parse_args()
    device = torch.device(args.device)
    model, dataset = load_model(args.checkpoint, device)
    evaluate(model, dataset, device, args.limit, args.batch_size)


if __name__ == "__main__":
    run_cli(main)
