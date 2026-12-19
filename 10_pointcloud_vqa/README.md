# 10 Point Cloud VQA

## 概要

VQA（Visual Question Answering）では、観測したデータと質問を組み合わせて回答します。この章の入力は1物体のXYZ点群と自然言語の質問です。[09](../09_pointcloud_captioning/README.md)で説明文に使った情報のうち、質問に関係する項目を選びます。

```text
質問 → 必要な項目を選択 ──┐
点群 → 計測・形状推定・検索 ┴→ 回答 ＋ 根拠
```

## 実行方法

[環境構築](../README.md)後にリポジトリのルートから実行します。標準のデモは追加データもLLMのダウンロードも不要です。

```bash
pixi run vqa --index 2 -q "最も長い軸は？"
```

```text
最長の軸はZです。
```

以下はこの章の `src` に移動して実行します。

```bash
cd 10_pointcloud_vqa/src
pixi run python query.py --index 0 -q "点数と形状を教えてください。"
pixi run python query.py --index 1 --interactive
```

`--interactive` は1件の点群に続けて質問できます。`q` で終了します。同じ点群の計測結果と分類特徴は再利用します。各質問は独立して処理されるため、対象の項目を毎回指定してください。

## 試してみる質問

| 質問 | 使う情報 | 確認すること |
| --- | --- | --- |
| 何点ありますか？ | `count` | ファイル入力なら読み込んだ全点を数える |
| 重心は？ | `centroid` | XYZ座標の算術平均 |
| 各軸の長さは？ | `extent` | 軸ごとの最大座標と最小座標の差 |
| 最も長い軸は？ | `longest_axes` | 球のデモではXYZの3軸が並ぶ |
| 形状を教えてください。 | `prediction` | 形状の推定候補 |
| 似た点群は？ | `neighbors` | 二乗L2距離の小さい順の候補 |
| 材質は何ですか？ | XYZから判断できない情報 | 標準の応答では回答できない旨を返す |

標準モードは `common/cloud_analysis.py` の `question_fields()` でキーワードを照合します。たとえば「点数と形状」なら2項目を返します。任意の言い換え、過去の会話の参照、複数物体の個数推定には対応していません。

## データとモデルを切り替える

デモの `--index` は0が球、1が直方体、2が円柱です。`--file` を使う場合は自分のPLY、PCD、LAS、LAZ、または `(N, 3)` のNPYを用意します。入力単位は自動変換しません。

```bash
pixi run python query.py --file ../data/sample.ply -q "重心と大きさは？" --visualize
pixi run python query.py --dataset modelnet10 --index 150 -q "何を表していますか？"
pixi run python query.py --dataset modelnet10 --index 150 -q "似た点群は？" --top-k 3
```

ModelNet10/40を使う場合は[09の準備手順](../09_pointcloud_captioning/README.md)を参照してください。`--index` はtest内の番号です。分類は03の重みを使い、検索は07の索引からtrainの候補だけを返します。類似検索の質問では、`--top-k` 省略時も最大3件を検索します。

### ローカルLLMで回答する

```bash
pixi run python query.py --index 2 --llm -q "横方向と縦方向の長さを比べてください。"
```

`--llm` は08と同じ `Qwen/Qwen2.5-0.5B-Instruct` を初回に取得します。`--llm ../models/my-chat-model` のようにローカルのチャットモデルも指定できます。LLMには質問、計測結果、推定候補を渡し、検索を行った場合は近傍も渡します。正解ラベルや入力ファイル名は渡しません。数値や単位の誤りがないかJSONと照合してください。

## 評価と出力

```bash
pixi run python evaluate.py
pixi run python query.py --index 1 -q "最も長い軸は？" --output ../outputs/box.json
```

`evaluate.py` では合成点群に関する6問で期待した語句が回答に含まれるかを確認します。同じ質問でも直方体と円柱で最長軸の答えが変わります。言い換えや否定を判定できない簡易指標なので、`outputs/evaluation.json` の個別回答も読んでください。

| ファイル | 内容 |
| --- | --- |
| `src/config.py` | 既定の質問と出力先 |
| `src/query.py` | 1問ずつの実行と対話入力 |
| `src/vqa_pipeline.py` | 根拠の選択と回答の生成 |
| `src/evaluate.py` | 固定質問の評価 |
| `src/test_vqa.py` | 質問の振り分け、複数項目、回答不能な質問をテスト |
| `outputs/vqa.json` | `history` に質問、回答、照合項目、根拠を保存 |

通常は実行ごとに同じJSONを更新します。次は[11 Point Cloud Agent](../11_pointcloud_agent/README.md)で、観測結果に応じて次の処理を選択します。
