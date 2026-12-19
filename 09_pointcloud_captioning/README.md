# 09 Point Cloud Captioning

## 概要

1件の点群を入力して、形状の候補、点数、外接箱の大きさを日本語で説明します。08の検索と文章生成を使い、どの記述が測定値に基づき、どの記述がモデルの推定かを確認します。

```text
XYZ → 点数・重心・軸平行境界箱 ────┐
    → 形状推定 ────────────────────┼→ 説明文と根拠のJSON
    → FAISSで類似検索（任意） ─────┘
```

## まず動かす

[ルートの環境構築](../README.md)を終えたら、この章の `src` で実行します。デモに学習済みファイルは要りません。

```bash
cd 09_pointcloud_captioning/src
pixi run python caption.py --index 1
pixi run python caption.py --index 2 --top-k 3
pixi run python evaluate.py
```

`--index 1` の出力例

```text
1024点からなる点群です。表面との平均誤差による推定候補は「直方体」です。外接箱の各軸の長さはX=3、Y=2、Z=1です。
```

ルートからの `pixi run caption --index 1` でも同じ処理を呼び出せます。

## 学習のポイント

1. `--index 0` は球、`1` は直方体、`2` はZ軸方向の円柱の表面を生成します。推定関数にはXYZ座標だけを渡します。
2. 座標の最大値と最小値の差から外接箱の各軸の長さを求めます。重心は全点の座標の平均です。
3. デモでは各形状の表面からのずれを比較します。最大の半幅で正規化した平均誤差が0.02以上なら「不明」とします。軸に沿った基本形状向けの簡易判定で、回転、欠損、薄い物体には弱い方法です。
4. `--top-k` を付けるとFAISSで類似点群を検索します。デモは軸の比率3値と表面誤差3値を使い、基本形状3件を検索します。二乗L2距離が小さい候補ほど特徴が近いことを示します。
5. 標準ではテンプレート、`--llm` では08の `LocalLLM` を使って根拠を文章にします。LLMの出力とJSONの測定値を比較してください。

## 手持ちの点群を使う

```bash
pixi run python caption.py --file ../data/sample.ply --output ../outputs/sample.json
pixi run python caption.py --file ../data/sample.npy --visualize
```

`--file` はPLY、PCD、LAS、LAZ、または数値配列 `(N, 3)` のNPYに対応します。ファイルは自分で `data` に配置します。計測は入力座標のまま行い、実寸の単位は仮定しません。色や法線は使いません。`--visualize` はGUIが使える環境で点群を青、外接箱を赤で表示します。

## ModelNet10 / 40 で分類・検索する

09〜11で共通の準備です。すでに同じデータセットの成果物がある場合は、必要な手順だけ実行してください。

| 用途 | 参照する成果物 |
| --- | --- |
| テスト点群 | `02_pointnet_classification/data/ModelNet10/` または `ModelNet40/` の `raw` と `processed` |
| ファイルまたはテスト点群の分類 | `03_pointnet2_classification/checkpoints/pointnet2_best_10.pth` または `pointnet2_best_40.pth` |
| 類似検索 | `07_pointcloud_embedding_faiss/embeddings/` の `embeddings.npy`、`labels.npy`、`indices.npy` と `faiss_index/flat_l2.index` |

1. [03](../03_pointnet2_classification/README.md) の `src/config.py` の `DATASET_TYPE` を `"modelnet10"` または `"modelnet40"` に設定します。03の `src` で `pixi run python train.py` を実行します。データは02のディレクトリに置かれます。
2. 検索を使う場合は [07](../07_pointcloud_embedding_faiss/README.md) の `src/config.py` で `DATASET_TYPE` を同じ値にし、`TRAIN_DIR` と `TEST_DIR` を両方とも `../../02_pointnet_classification/data/ModelNet10/` または `../../02_pointnet_classification/data/ModelNet40/` に合わせます。`NORMALIZE_EMBEDDING = True`、`INDEX_TYPE = "flat_l2"` を使います。
3. 07の `src` で `pixi run python build_embeddings.py`、続いて `pixi run python build_faiss_index.py` を実行します。07は両データセットで同じ保存先を使うので、切り替える際は必要に応じて既存の成果物を退避してください。

09の `src` に戻って実行します。

```bash
pixi run python caption.py --dataset modelnet10 --index 150
pixi run python caption.py --dataset modelnet10 --index 150 --top-k 3
pixi run python caption.py --dataset modelnet10 --file ../data/sample.ply
```

`--index` は **test内の0始まりの番号** です。02のメッシュから1,024点を採り、単位球に正規化した座標を計測します。`--file` を併用すると入力はファイルに切り替わります。分類用に点数・座標を揃えても、ファイルの計測値は元のままです。

PointNet++の同じ1,024次元特徴を分類と検索に使います。分類の `score` はsoftmaxの最大値です。07の索引にはtrainとtestが入るため、検索結果はtrainに絞ります。検索結果の `index` は07の結合データセット上の番号です。

## ローカルLLMを使う

```bash
pixi run python caption.py --index 1 --llm
pixi run python caption.py --index 1 --llm ../models/my-chat-model --device cpu
```

`--llm` 単独では `Qwen/Qwen2.5-0.5B-Instruct` を初回に取得します。チャットテンプレート付きのローカルモデルのパスも渡せます。LLMへの入力は計測値と候補です。点群特徴を直接言語モデルへ渡す方法は[12](../12_multimodal_3d_llm/README.md)で扱います。

## ファイル構成と出力

| ファイル | 役割 |
| --- | --- |
| `src/config.py` | 保存先と生成指示 |
| `src/caption.py` | 1件の入力と出力 |
| `src/caption_pipeline.py` | 根拠の収集と文章生成 |
| `src/evaluate.py` | 合成点群3件で形状名と点数の記載を集計 |
| `src/test_caption.py` | 拡大・平行移動後の推定と不正な入力をテスト |
| `../common/cloud_data.py` | 点群の生成、読み込み、PointNet++の推論 |
| `../common/cloud_analysis.py` | 計測、形状推定、FAISS検索 |
| `../common/cloud_cli.py` | 09〜11の共通引数、LLM、JSON保存、可視化 |

`outputs/caption.json` の `caption` が生成文、`evidence` が計測結果・推定候補・任意の検索結果です。`outputs/evaluation.json` は期待語句が文中にあるかを集計します。語句の一致だけでは文全体の正確さは評価できません。同じ出力先は実行ごとに更新されます。

次は [10 Point Cloud VQA](../10_pointcloud_vqa/README.md) で、質問ごとに必要な情報を選びます。
