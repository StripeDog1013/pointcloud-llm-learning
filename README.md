# pointcloud-llm-learning

点群処理、深層学習、FAISSによる類似検索、LLM・RAGを学習するプロジェクトです。

## 環境構築（pixi）

リポジトリのルートディレクトリで実行してください。Python 3.12 と依存ライブラリが `.pixi/envs/default` にセットアップされます。

```bash
pixi install --locked
```

- macOS（Apple Silicon）では PyTorch の MPS を利用できます。
- Linux（x86_64）・Windows（x64）のデフォルト環境はCPU向けです。
- FAISS は `faiss-cpu` を使用します。Windows の環境には `torchaudio` は含まれません。

Linux または Windows の NVIDIA GPU で学習する場合は、CUDA 12.6 対応の環境を使用できます。対応ドライバーが必要です。

```bash
pixi install --locked -e cuda
pixi run -e cuda check-env
```

## 実行方法

各章の `src` ディレクトリをカレントディレクトリにして実行します。データ、モデル、出力先の設定は `src` からの相対パスを使用しています。

環境チェック（初回は Hugging Face のモデルをダウンロードします）

```bash
pixi run check-env
```

点群検索の可視化（`07_pointcloud_embedding_faiss/src/config.py` の `DATASET_TYPE` に対応するデータセットと Embedding を事前に用意してください）

```bash
pixi run build-faiss-index
pixi run visualize-search
```

各章の `src` に移動して `pixi run python スクリプト名.py` を実行することもできます。
CUDA 環境で実行する場合は `pixi run -e cuda python スクリプト名.py` を使用します。

JupyterLab を使用する場合はルートディレクトリで実行します。

```bash
pixi run jupyter lab
```

VS Code では `Python: Select Interpreter` から `.pixi/envs/default/bin/python`（Windows の場合は `.pixi/envs/default/python.exe`）を選択し、スクリプトのあるディレクトリで実行してください。

## 章をまたぐ共通処理

各章の `src/config.py` でデータセットや学習条件を選び、スクリプトから [common/](common/) の実装を呼び出します。章ごとに値を変える場合は、その章の `config.py` で共通の初期値を読み込んだ後に上書きします。

| 目的 | 実装 |
| --- | --- |
| GPU番号、学習条件、PointNet++のサンプリング設定を変える | [defaults.py](common/defaults.py) |
| CUDA・MPS・CPUの選択と乱数の固定 | [device.py](common/device.py) |
| 点群の入出力、正規化、最遠点サンプリング、表示 | [point_io.py](common/point_io.py)、[point_utils.py](common/point_utils.py)、[visualize_utils.py](common/visualize_utils.py) |
| ModelNetのクラス順、データの分割、自前データの読み込み | [modelnet.py](common/modelnet.py)、[classification_data.py](common/classification_data.py) |
| 02〜05の学習と評価、推論、コマンドの実行手順 | [classification.py](common/classification.py)、[classification_cli.py](common/classification_cli.py) |
| PointNet++の分類器と部品分割でも使うSet Abstraction | [pointnet2.py](common/pointnet2.py)、[pointnet2_layers.py](common/pointnet2_layers.py) |
| 03の重みと07の索引の保存先、07・08の特徴抽出 | [embedding_paths.py](common/embedding_paths.py)、[embedding_model.py](common/embedding_model.py) |

デバイス情報だけを確認する場合は、ルートで `pixi run python -m common.device` を実行します。

## 点群処理から検索まで（00〜08）

00で環境を確認し、[01](01_open3d_basics/README.md) で点群の入出力と可視化を試します。分類の [02](02_pointnet_classification/README.md)〜[05](05_point_transformer/README.md) はデータセットと評価方法を共有しています。[06](06_pointcloud_segmentation/README.md) では各点の部品を予測します。

[07の類似検索](07_pointcloud_embedding_faiss/README.md) と [08のRAG](08_pointcloud_rag/README.md) には [03のPointNet++](03_pointnet2_classification/README.md) の学習済み重みが必要です。

1. 03・07・08の各 `src/config.py` の `DATASET_TYPE` を揃えます。初期値は03が `modelnet10`、07・08が `modelnet40` です。
2. 03で `train.py` を実行します。ModelNetの保存先は全章で `02_pointnet_classification/data/` 配下を共有します。
3. 07で `build_embeddings.py`、`build_faiss_index.py` の順に実行してから、08で `query.py` を実行します。データセットや重みを変えたときは07の両ファイルを再実行してください。

デバイス選択、分類、部品分割、検索、RAGの回帰テストはリポジトリのルートで実行できます。学習済みの重みやデータのダウンロードは不要です。

```bash
pixi run test-point-basics
```

## 点群と言語を組み合わせる（09〜12）

環境構築後、リポジトリのルートで実行できます。標準のデモは球、直方体、円柱を生成するので、ModelNet、学習済みの重み、外部APIは不要です。

| 章 | 試すこと | コマンド |
| --- | --- | --- |
| [09 Point Cloud Captioning](09_pointcloud_captioning/README.md) | 直方体の形や寸法を説明する | `pixi run caption --index 1` |
| [10 Point Cloud VQA](10_pointcloud_vqa/README.md) | 円柱の長い軸を質問する | `pixi run vqa --index 2 -q "最も長い軸は？"` |
| [11 Point Cloud Agent](11_pointcloud_agent/README.md) | 質問に応じて計測・分類・検索を行う | `pixi run pointcloud-agent` |
| [12 Multimodal 3D LLM](12_multimodal_3d_llm/README.md) | 点群と質問を入力するモデルを学習・評価・推論する | `pixi run multimodal-3d-llm` |

09〜11は標準でルールを使い、`--llm` を付けると08のローカルLLMで文章を生成します。12は標準で小型Transformerを学習し、`--llm` を付けると事前学習済みLLMの重みを固定して点群側を学習します。初回の `--llm` 実行時はモデルの取得が必要です。

詳細なコマンド、ModelNet10/40の準備、JSON出力の読み方は各章のREADMEを参照してください。上のタスクに渡すファイルの相対パスは各章の `src` が基準です。

09〜12の自動テストは `pixi run test-point-language` で実行できます。CPUと合成点群を使用します。
