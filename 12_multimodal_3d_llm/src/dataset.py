"""点群と質問・回答のペア。クラス名から短い教師文を作る。"""

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

from config import DEMO_POINTS, QUESTIONS
from common.cloud_data import DEMO_NAMES, SPLIT_SIZES, class_names, demo_points, load_embeddings
from common.point_utils import normalize_points_numpy


def create_split(dataset: str, train: bool, limit: int | None = None):
    """デモでは別の乱数系列を使用し、07の配列はtrain/test境界で分ける。"""
    if dataset == "demo":
        count = (24 if train else 6) * len(DEMO_NAMES)
        if limit:
            count = min(count, limit)
        labels = np.arange(count) % len(DEMO_NAMES)
        start = 0 if train else 10000
        inputs = np.stack([
            normalize_points_numpy(demo_points(int(label), start + i, DEMO_POINTS))
            for i, label in enumerate(labels)
        ])
    else:
        features, targets = load_embeddings(dataset)
        boundary, _ = SPLIT_SIZES[dataset]
        split = slice(None, boundary) if train else slice(boundary, None)
        inputs, labels = features[split], targets[split]

    if limit and limit < len(labels):
        # ModelNetはクラス順に並ぶため、先頭だけに偏らないように抜き出す。
        indices = np.linspace(0, len(labels) - 1, limit, dtype=int)
        inputs, labels = inputs[indices], labels[indices]
    return torch.tensor(inputs, dtype=torch.float32), labels


def target_text(name: str, question: str) -> str:
    return f"{name}を表す点群です。" if question == QUESTIONS[0] else name


class TextCodec:
    """小型モデルは文字単位、事前学習済みモデルは付属のChat Templateで符号化。"""

    def __init__(self, dataset: str, tokenizer=None):
        self.tokenizer = tokenizer
        if tokenizer is not None:
            self.eos = tokenizer.eos_token_id
            if self.eos is None:
                raise ValueError("EOSトークンのある言語モデルを指定してください。")
            self.pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else self.eos
            return

        self.pad, self.bos, self.eos = 0, 1, 2
        corpus = "".join(QUESTIONS) + "".join(
            target_text(name, q) for name in class_names(dataset) for q in QUESTIONS
        )
        self.chars = ["", "", "", *sorted(set(corpus))]
        self.ids = {char: i for i, char in enumerate(self.chars)}

    def prompt(self, question: str) -> list[int]:
        if self.tokenizer is not None:
            messages = [
                {"role": "system", "content": "冒頭の点群特徴を読み、短く答えてください。"},
                {"role": "user", "content": question},
            ]
            tokens = self.tokenizer.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=True, return_dict=False
            )
            if not tokens:
                raise ValueError("トークン列が空です。モデルとTokenizerの組み合わせを確認してください。")
            return tokens
        if question not in QUESTIONS:
            raise ValueError(f"小型モデルの質問は次の2種類です。{QUESTIONS}")
        return [self.bos, *[self.ids[c] for c in question]]

    def target(self, text: str) -> list[int]:
        if self.tokenizer is not None:
            return self.tokenizer.encode(text, add_special_tokens=False) + [self.eos]
        return [self.ids[c] for c in text] + [self.eos]

    def decode(self, tokens: list[int]) -> str:
        if self.eos in tokens:
            tokens = tokens[:tokens.index(self.eos)]
        if self.tokenizer is not None:
            return self.tokenizer.decode(tokens, skip_special_tokens=True).strip()
        return "".join(self.chars[i] for i in tokens)


class PointTextDataset(Dataset):
    def __init__(self, dataset: str, codec: TextCodec, limit: int | None = None):
        self.inputs, self.labels = create_split(dataset, train=True, limit=limit)
        self.pairs = {}
        for label, name in enumerate(class_names(dataset)):
            for question in QUESTIONS:
                prompt = codec.prompt(question)
                target = codec.target(target_text(name, question))
                # 質問の部分を-100にし、回答とEOSだけを損失の対象にする。
                self.pairs[label, question] = (
                    torch.tensor(prompt + target),
                    torch.tensor([-100] * len(prompt) + target),
                )
        self.pad = codec.pad

    def __len__(self):
        return len(self.inputs) * len(QUESTIONS)

    def __getitem__(self, index):
        row, q = divmod(index, len(QUESTIONS))
        pair = self.pairs[int(self.labels[row]), QUESTIONS[q]]
        return self.inputs[row], *pair

    def collate(self, batch):
        points, ids, labels = zip(*batch)
        return (
            torch.stack(points),
            pad_sequence(ids, batch_first=True, padding_value=self.pad),
            pad_sequence(labels, batch_first=True, padding_value=-100),
        )
