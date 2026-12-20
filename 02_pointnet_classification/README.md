# 02 PointNet Classification

PointNetで1つの点群を1つのクラスに分類します。各点に同じネットワークを適用し、Max Poolingで点群全体を表す特徴にまとめます。`model.py` では座標と特徴を整列する変換行列も学習します。

## 実行方法

リポジトリのルートで `pixi install` を済ませてから、次の順に実行します。

```bash
cd 02_pointnet_classification/src
pixi run python dataset.py
pixi run python model.py
pixi run python train.py
pixi run python evaluate.py
pixi run python inference.py
```

初回はPyTorch GeometricがModelNetをダウンロードします。`dataset.py` で点群の形状 `(バッチサイズ, 1024, 3)` とクラス番号を確認できます。`evaluate.py` は保存した重みでテストデータの損失と正解率を計算します。

Open3Dを表示できる環境では、`pixi run python visualize_samples.py` でサンプルを確認できます。`pixi run python run_all.py` は可視化を含めて一通り実行します。

## データセットと保存先

02〜05のデータの準備は [common/classification_data.py](../common/classification_data.py)、学習と評価は [common/classification.py](../common/classification.py) にまとめています。この章では `model.py` の `regularization()` で変換行列の正則化項を加えます。

`src/config.py` の `DATASET_TYPE` で学習と評価の対象を選びます。以下のパスはこの章のディレクトリが基準です。

| 設定 | データ | 保存する重み |
| --- | --- | --- |
| `modelnet10`（初期値） | `data/ModelNet10/` | `checkpoints/pointnet_best_10.pth` |
| `modelnet40` | `data/ModelNet40/` | `checkpoints/pointnet_best_40.pth` |
| `folder` | `data/train/`、`data/test/` | `checkpoints/pointnet_best_folder.pth` |

自前の点群は `data/train/chair/sample.ply` のようにクラス名ごとに分け、テスト用の点群も同じ名前のフォルダに置きます。クラス番号は学習側のフォルダ名を昇順に並べて決めます。テスト側に一部のクラスがなくても番号は変わりません。

## 1ファイルを分類する

```bash
pixi run python inference.py --dataset_type folder --input ../data/test/chair/sample.ply
```

PLY、PCD、LAS、LAZ、OFFに対応します。`--input` を省略するとModelNetでは椅子のサンプル、`folder` ではテスト用の先頭ファイルを使います。別の重みは `--checkpoint` で指定できます。

次の [03 PointNet++](../03_pointnet2_classification/README.md) では近傍ごとの特徴を階層的に抽出します。
