"""
llm.py

Hugging Face Transformersを利用して、
RAG用Promptから自然言語回答を生成する。
"""

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
)

if __package__:
    from . import config
else:
    import config


class LocalLLM:
    """
    Hugging Face上のInstructionモデルを利用した
    ローカルLLMラッパー。

    Parameters
    ----------
    model_name:
        Hugging Faceモデル名。

    device:
        使用デバイス。
        Noneの場合は自動判定する。
    """

    def __init__(
        self,
        model_name: str = config.LLM_MODEL_NAME,
        device: torch.device | None = None,
    ) -> None:
        self.model_name = model_name

        self.device = (
            device
            if device is not None
            else self._get_device()
        )

        print(
            f"LLM model  : {self.model_name}"
        )
        print(
            f"LLM device : {self.device}"
        )

        self.tokenizer = (
            AutoTokenizer.from_pretrained(
                self.model_name,
            )
        )

        self.model = (
            AutoModelForCausalLM.from_pretrained(
                self.model_name,
                dtype=self._get_dtype(),
            )
        )

        self.model.to(
            self.device
        )

        self.model.eval()

    @staticmethod
    def _get_device() -> torch.device:
        """
        使用デバイスを取得する。
        """
        if torch.cuda.is_available():
            return torch.device(
                f"cuda:{config.CUDA_ID}"
            )

        if (
            torch.backends.mps.is_available()
        ):
            return torch.device("mps")

        return torch.device("cpu")

    def _get_dtype(
        self,
    ) -> torch.dtype:
        """
        デバイスに応じたdtypeを取得する。
        """
        if self.device.type == "cuda":
            return torch.float16

        if self.device.type == "mps":
            return torch.float16

        return torch.float32

    def prepare_inputs(
        self,
        messages: list[dict[str, str]],
    ) -> dict[str, torch.Tensor]:
        """
        Chat Templateを適用してモデル入力を生成する。

        Parameters
        ----------
        messages:
            [
                {
                    "role": "system",
                    "content": "..."
                },
                {
                    "role": "user",
                    "content": "..."
                }
            ]

        Returns
        -------
        dict[str, torch.Tensor]

        主なshape:
            input_ids:
                (B, sequence_length)

            attention_mask:
                (B, sequence_length)
        """
        inputs = (
            self.tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                return_dict=True,
                return_tensors="pt",
            )
        )

        inputs = {
            key: value.to(
                self.device
            )
            for key, value
            in inputs.items()
        }
        if not inputs["input_ids"].numel():
            raise ValueError("トークン列が空です。モデルとTokenizerの組み合わせを確認してください。")

        # input_ids:
        # (1, sequence_length)

        # attention_mask:
        # (1, sequence_length)

        return inputs

    @torch.inference_mode()
    def generate(
        self,
        messages: list[dict[str, str]],
        max_new_tokens: int = (
            config.LLM_MAX_NEW_TOKENS
        ),
    ) -> str:
        """
        messagesから回答を生成する。

        Parameters
        ----------
        messages:
            Chat Template形式のmessages。

        max_new_tokens:
            最大生成トークン数。

        Returns
        -------
        str
            LLMの回答。
        """
        inputs = self.prepare_inputs(
            messages
        )

        input_ids = inputs[
            "input_ids"
        ]
        # input_ids : (1, sequence_length)

        input_length = input_ids.shape[1]

        generation_kwargs = {
            "max_new_tokens": (
                max_new_tokens
            ),
            "do_sample": (
                config.LLM_DO_SAMPLE
            ),
            "pad_token_id": (
                self.tokenizer.eos_token_id
            ),
        }

        if config.LLM_DO_SAMPLE:
            generation_kwargs.update(
                {
                    "temperature": (
                        config.LLM_TEMPERATURE
                    ),
                    "top_p": config.LLM_TOP_P,
                }
            )

        output_ids = self.model.generate(
            **inputs,
            **generation_kwargs,
        )
        # output_ids:
        # (1, sequence_length + generated_length)

        generated_ids = output_ids[
            :,
            input_length:
        ]
        # (1, sequence_length + generated_length)
        # -> (1, generated_length)

        response = self.tokenizer.decode(
            generated_ids[0],
            skip_special_tokens=True,
        )

        return response.strip()


def main() -> None:
    """
    LLM単体の動作確認。
    """
    llm = LocalLLM()

    messages = [
    {
        "role": "system",
        "content": (
            "あなたは3次元点群を解析するアシスタントです。"
            "与えられた検索結果を根拠として回答してください。"
            "検索結果に明確な傾向がある場合は、その傾向を説明してください。"
        ),
    },
    {
        "role": "user",
        "content": (
            "類似点群の検索結果では、上位5件のうち4件がchairでした。"
            "chairは一人が座るための家具で、"
            "通常は座面、背もたれ、脚を持ちます。"
            "この点群が何を表している可能性が高いか説明してください。"
        ),
    },
]

    print("=" * 70)
    print("LLM Response")
    print("=" * 70)

    response = llm.generate(
        messages
    )

    print(response)


if __name__ == "__main__":
    main()
