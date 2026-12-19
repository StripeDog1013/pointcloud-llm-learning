"""点群を連続値のトークン列に変換し、質問の前に連結する。"""

import torch
from torch import nn
import torch.nn.functional as F

from config import HIDDEN_SIZE, MAX_NEW_TOKENS, PREFIX_LENGTH
from common.cloud_cli import load_llm
from dataset import TextCodec


class PointEncoder(nn.Module):
    """デモ用の小型PointNet。各点に共通のMLPを通して最大値を取る。"""

    def __init__(self):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(3, 32), nn.ReLU(), nn.Linear(32, 64), nn.ReLU())

    def forward(self, xyz):
        return self.mlp(xyz).amax(dim=1)  # (B, N, 3) -> (B, 64)


class TinyDecoder(nn.Module):
    """未来の位置を遮蔽した自己注意で次の文字を予測する。"""

    def __init__(self, vocab_size: int):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, HIDDEN_SIZE)
        self.position = nn.Embedding(128, HIDDEN_SIZE)
        layer = nn.TransformerEncoderLayer(
            HIDDEN_SIZE, nhead=4, dim_feedforward=128, dropout=0.0, batch_first=True,
        )
        self.blocks = nn.TransformerEncoder(layer, num_layers=2)
        self.head = nn.Linear(HIDDEN_SIZE, vocab_size)

    def forward(self, embeddings: torch.Tensor) -> torch.Tensor:
        length = embeddings.size(1)
        positions = torch.arange(length, device=embeddings.device)
        mask = torch.ones(length, length, device=embeddings.device, dtype=torch.bool).triu(1)
        hidden = self.blocks(embeddings + self.position(positions), mask=mask)
        return self.head(hidden)


class PointLanguageModel(nn.Module):
    def __init__(self, dataset: str, llm_name: str | None, device: torch.device):
        super().__init__()
        local = load_llm(llm_name, device)
        self.codec = TextCodec(dataset, local.tokenizer if local else None)
        self.frozen = local is not None
        if local:
            self.decoder = local.model.requires_grad_(False).eval()
            hidden = self.decoder.get_input_embeddings().weight.shape[1]
        else:
            self.decoder = TinyDecoder(len(self.codec.chars))
            hidden = HIDDEN_SIZE

        # ModelNetでは07で計算済みのPointNet++特徴をそのまま使う。
        self.encoder = PointEncoder() if dataset == "demo" else nn.Identity()
        self.projector = nn.Sequential(
            nn.Linear(64 if dataset == "demo" else 1024, 128),
            nn.GELU(),
            nn.Linear(128, PREFIX_LENGTH * hidden),
            nn.Unflatten(1, (PREFIX_LENGTH, hidden)),
            nn.LayerNorm(hidden),
        )
        self.to(device)

    def point_tokens(self, inputs: torch.Tensor) -> torch.Tensor:
        # (B, N, 3) または (B, 1024) -> (B, PREFIX_LENGTH, hidden)
        prefix = self.projector(self.encoder(inputs))
        if self.frozen:
            # 事前学習済みモデルの入力埋め込みに近いスケールで初期化する。
            prefix = prefix * getattr(self.decoder.config, "initializer_range", 0.02)
        return prefix

    def logits(self, prefix: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        if self.frozen:
            text = self.decoder.get_input_embeddings()(ids)
            sequence = torch.cat([prefix.to(text.dtype), text], dim=1)
            return self.decoder(inputs_embeds=sequence, use_cache=False).logits
        text = self.decoder.embedding(ids)
        return self.decoder(torch.cat([prefix, text], dim=1))

    def forward(self, inputs, ids, labels):
        prefix = self.point_tokens(inputs)
        logits = self.logits(prefix, ids)
        # 位置tの出力で位置t+1を予測。点群、質問、右パディングは採点しない。
        targets = F.pad(labels, (PREFIX_LENGTH, 0), value=-100)
        return F.cross_entropy(
            logits[:, :-1].float().reshape(-1, logits.size(-1)),
            targets[:, 1:].reshape(-1), ignore_index=-100,
        )

    @torch.inference_mode()
    def generate(self, inputs: torch.Tensor, question: str) -> list[str]:
        """推論時は正解文を入力せず、同じ質問で複数の点群を一括処理する。"""
        prefix = self.point_tokens(inputs)
        prompt = torch.tensor(self.codec.prompt(question), device=inputs.device)
        ids = prompt.expand(len(inputs), -1)
        done = torch.zeros(len(inputs), dtype=torch.bool, device=inputs.device)
        for _ in range(MAX_NEW_TOKENS):
            token = self.logits(prefix, ids)[:, -1].argmax(dim=-1)
            ids = torch.cat([ids, token[:, None]], dim=1)
            done |= token == self.codec.eos
            if done.all():
                break
        return [self.codec.decode(row) for row in ids[:, len(prompt):].tolist()]

    def trainable_state(self) -> dict:
        """凍結した外部LLMをチェックポイントに複製しない。"""
        return {name: p.detach().cpu() for name, p in self.named_parameters() if p.requires_grad}
