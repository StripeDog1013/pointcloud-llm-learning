# 12 Multimodal 3D LLM

## 概要

点群と質問を一緒に入力し、回答を1トークンずつ生成するモデルを作ります。09〜11で使った計測値の文章化を経由せず、**点群の特徴ベクトルを言語モデルの入力埋め込みに変換する**ことがこの章の課題です。

```text
XYZ → 小型PointNet ─────────┐
                            ├→ 投影層 → 4個の点群トークン ─┐
07のPointNet++特徴 ─────────┘                             │
質問 → トークン化 → 単語・文字の埋め込み ─────────────────┴→ 連結
                                                            ↓
                                                   因果言語モデル
                                                            ↓
                                                       回答とEOS
```

## 最初の実験

[環境構築](../README.md)後にリポジトリのルートから1コマンドで学習、保存、再読み込み、評価、推論まで実行できます。デモはCPUでも実行でき、追加のモデルやデータの取得は不要です。

```bash
pixi run multimodal-3d-llm
```

個別に試す場合はこの章の `src` に移動します。以降のコマンドはすべてここで実行します。

```bash
cd 12_multimodal_3d_llm/src
pixi run python train.py --device cpu
pixi run python evaluate.py --device cpu
pixi run python inference.py --index 1
pixi run python inference.py --index 1 -q "形状の名前は？"
```

同じ点群に異なる質問をした場合の出力例

```text
この点群を説明してください。 直方体を表す点群です。
形状の名前は？ 直方体
```

学習を短く試すには `pixi run python run_all.py --epochs 2 --checkpoint ../checkpoints/trial.pt` を使います。引数を省略すると同じデータ・モデルの既定のチェックポイントを更新します。

## データの作り方

| 入力 | 学習用 | テスト用 | 点群の表現 |
| --- | --- | --- | --- |
| `demo` | 72件 | 18件 | 128点のXYZ |
| `modelnet10` | 3,991件 | 908件 | 07の1,024次元特徴 |
| `modelnet40` | 9,843件 | 2,468件 | 07の1,024次元特徴 |

デモでは球、直方体、円柱の順にサンプルを繰り返し、学習とテストで異なる乱数列を使います。各点群を重心で中心化し、単位球に正規化します。テストの `--index` は0〜17です。基本形状は同じで、表面のサンプル位置が変わります。

1件の点群から以下の2組の教師データを作ります。ModelNetでは `chair` などの英語クラス名を使います。

| 質問 | 教師文の例 |
| --- | --- |
| この点群を説明してください。 | 球を表す点群です。 |
| 形状の名前は？ | 球 |

クラス名を使うのは教師文の作成と採点です。推論に入力するのは点群側の特徴と質問だけです。自由記述のデータセットを使った評価や、未知の物体への汎化はこの実験の対象外です。

## モデルの仕組み

### 1. 点群の符号化

デモでは全点に共通のMLPを適用して、点方向に最大値を取ります。得られる特徴は `(B, 64)` です。ModelNetでは07が保存した `(B, 1024)` を使います。ここで `B` はバッチサイズです。

### 2. 投影層と入力の結合

投影層が点群特徴を `(B, 4, H)` に変換します。`H` は言語モデルの埋め込み次元です。この4個の連続ベクトルをテキストの前に並べます。`H` は小型モデルでは48、事前学習済みLLMでは入力埋め込みから取得します。

```text
入力    [点群 × 4] [質問] [回答] [EOS] [余白]
損失    [  無視  ] [無視] [採点] [採点] [無視]
```

### 3. 学習と生成

学習では正解の文字列を右側に連結し、位置 `t` の出力で位置 `t+1` を予測します。未来のトークンを見られないように因果マスクを使います。点群、質問、右パディングのラベルは `-100` にし、回答と終了トークンの交差エントロピーだけを最小化します。

推論では点群と質問から始め、最も確率の高いトークンを順に追加します。EOSまたは32トークンで終了します。`evaluate.py` は生成文と教師文を文字列で比較し、質問別に完全一致率を表示します。意味の近い言い換えでも不一致になります。

## ModelNetで試す

[09の準備手順](../09_pointcloud_captioning/README.md)に沿って、07で正規化済みの `embeddings.npy`、`labels.npy`、`indices.npy` を作成します。この章の学習・テストにはFAISS索引は不要です。07の配列はtrain、testの順で、学習には先頭のtrain部分だけを使います。

```bash
pixi run python run_all.py --dataset modelnet10 --epochs 6 --batch-size 64 --index 150
pixi run python evaluate.py --checkpoint ../checkpoints/modelnet10_tiny.pt
pixi run python inference.py --checkpoint ../checkpoints/modelnet10_tiny.pt --index 150 -q "形状の名前は？"
```

ModelNet40なら07のデータを切り替えて `--dataset modelnet40` を指定します。`--limit 60` で処理する点群数を制限できます。`run_all.py` では学習と評価の双方に適用し、最後の推論の `--index` は元のtest内の番号で指定します。

### 自分のファイルで推論する

```bash
pixi run python inference.py --file ../data/sample.ply
pixi run python inference.py --checkpoint ../checkpoints/modelnet10_tiny.pt --file ../data/sample.ply
```

PLY、PCD、LAS、LAZ、XYZのNPYを使えます。デモで学習した場合は128点を抽出します。ModelNetで学習した場合は03の対応する学習済みPointNet++を使い、入力ファイルから特徴量を計算します。学習した形状に含まれない物体にも既知のクラス名を返す場合があります。

## 事前学習済みLLMとの接続

標準モデルは文字単位の小型Transformerで、質問は上の2種類に限定しています。`--llm` を指定すると08と同じ `Qwen/Qwen2.5-0.5B-Instruct` を使います。初回はモデルのダウンロードと、学習時にLLMを保持できるメモリが必要です。

```bash
pixi run python train.py --llm --epochs 1 --limit 6 --batch-size 1
pixi run python inference.py --checkpoint ../checkpoints/demo_adapter.pt --index 2
pixi run python evaluate.py --checkpoint ../checkpoints/demo_adapter.pt --limit 3
```

この短い例は接続確認用です。学習量を増やすには `--limit` を外し、エポック数を調整してください。チャットテンプレートが利用できる互換モデルを `--llm ../models/my-chat-model` で指定することもできます。

| 設定 | 更新するパラメータ | 固定するもの |
| --- | --- | --- |
| デモ・小型モデル | PointNet、投影層、言語モデル | なし |
| ModelNet・小型モデル | 投影層、言語モデル | 07の特徴量 |
| デモ・`--llm` | PointNet、投影層 | 事前学習済みLLM |
| ModelNet・`--llm` | 投影層 | 07の特徴量、事前学習済みLLM |

`--llm` ではChat Templateで質問を符号化し、点群特徴とテキストを `inputs_embeds` で渡します。外部LLMの重みはチェックポイントに含めないため、復元時にも同じモデル名またはパスが必要です。自由な質問も入力できますが、教師データは2種類の質問に限られます。

## ファイル構成

| ファイル | 内容 |
| --- | --- |
| `src/config.py` | 質問、特徴次元、学習設定、出力先 |
| `src/dataset.py` | データ分割、教師文、トークン化、バッチ化 |
| `src/model.py` | 点群エンコーダ、投影層、言語モデル、生成 |
| `src/train.py` | AdamWによる学習と保存 |
| `src/evaluate.py` | test上の回答と完全一致率 |
| `src/inference.py` | 保存済みモデルの復元と1件の生成 |
| `src/run_all.py` | 学習から推論まで一括実行 |
| `src/test_model.py` | 点の順序、因果マスク、勾配、重みの復元をテスト |
| `checkpoints/*_tiny.pt`、`checkpoints/*_adapter.pt` | 学習した重みと設定 |
| `logs/*.json` | 設定とエポックごとの損失 |
| `outputs/evaluation.json`、`outputs/prediction.json` | 評価の各回答と1件の推論結果 |

同じファイル名の出力は次回実行時に更新されます。`--device cpu` でCPUを明示できます。CUDA環境の準備は[ルートのREADME](../README.md)を参照してください。
