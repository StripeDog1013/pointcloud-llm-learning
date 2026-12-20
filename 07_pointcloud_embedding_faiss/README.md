# 07 Point Cloud Embedding + FAISS

## 概要

本セクションでは、PointNet++で学習済みの分類モデルを特徴抽出器（Embedding Model）として利用し、点群データの類似検索（Similarity Search）を行います。

[common/embedding_model.py](../common/embedding_model.py) で分類層の直前の特徴ベクトル（Embedding）を取得し、それらをFAISSへ登録することで高速な近傍探索を実現します。

本章で学ぶ内容

- PointNet++をEmbedding Modelとして利用する方法
- Embeddingの生成
- FAISS Indexの構築
- 類似点群検索
- Open3Dによる検索結果の可視化

---

# フォルダ構成

```text
07_pointcloud_embedding_faiss/
│
├── embeddings/
├── faiss_index/
│
├── src/
│   ├── config.py
│   ├── embedding_utils.py
│   ├── test_search.py
│   ├── build_embeddings.py
│   ├── build_faiss_index.py
│   ├── search.py
│   └── visualize_search.py
│
└── README.md
```

07・08は [common/modelnet.py](../common/modelnet.py) で学習用とテスト用の点群を順に連結します。特徴抽出には03と同じ [PointNet++](../common/pointnet2.py) を使い、重みと索引のパスを [common/embedding_paths.py](../common/embedding_paths.py) で決めます。

---

# 学習の流れ

```
ModelNet
     │
     ▼
PointNet++
     │
     ▼
Embedding抽出
     │
     ▼
embeddings.npy
     │
     ▼
FAISS Index作成
     │
     ▼
類似点群検索
     │
     ▼
Open3D可視化
```

---

# Embeddingとは

通常の分類モデルでは

```
Point Cloud
      │
      ▼
PointNet++
      │
      ▼
1024次元特徴
      │
      ▼
Linear
      │
      ▼
Class
```

となります。

本章では分類層を使用せず、

```
Point Cloud
      │
      ▼
PointNet++
      │
      ▼
1024次元Embedding
```

のみを取り出します。

Embedding同士の距離を比較することで、

- 形状が似ている
- 特徴が似ている

点群を検索できます。

---

# Embedding生成

先に [03](../03_pointnet2_classification/README.md) でPointNet++を学習し、この章の `src/config.py` の `DATASET_TYPE` を学習時の値に揃えます。03の初期値は `modelnet10`、この章は `modelnet40` です。

| 設定 | 02のデータ | 03の学習済み重み |
| --- | --- | --- |
| `modelnet10` | `data/ModelNet10/` | `checkpoints/pointnet2_best_10.pth` |
| `modelnet40` | `data/ModelNet40/` | `checkpoints/pointnet2_best_40.pth` |

データと重みのパスは自動で切り替わります。生成物の保存先は共通なので、データセットや重みを変えたときはEmbeddingとFAISS索引の両方を作り直します。

各コマンドは、この章の `src` ディレクトリで実行します。

```
pixi run python build_embeddings.py
```

生成されるファイル

```
embeddings/
├── embeddings.npy
├── labels.npy
└── indices.npy
```

### embeddings.npy

各点群のEmbedding

```
(num_samples, embedding_dim)
```

ModelNet10では学習用3,991件、テスト用908件の順に連結します。

```
(4899, 1024)
```

---

### labels.npy

各Embeddingに対応するラベル

```
(num_samples,)
```

---

### indices.npy

元データセットのインデックス

```
(num_samples,)
```

可視化時に元の点群を取得するために利用します。

---

# FAISS Index作成

```
pixi run python build_faiss_index.py
```

生成されるファイル

```
faiss_index/
└── flat_l2.index
```

`INDEX_TYPE = "flat_ip"` の場合は `flat_ip.index` に保存します。クラスと元データの番号は `labels.npy` と `indices.npy` から取得します。

---

# 類似検索

```
pixi run python search.py
```

登録済みの点群を指定するため、自分自身も検索候補に含まれます。取得件数は `TOP_K` と登録件数の小さい方が上限です。以下はModelNet10の表示例です。

```
Query Label : 0

1  index=    0  label= 0  score=0.000000
2  index=   34  label= 0  score=0.019728
3  index= 4035  label= 0  score=0.022081
```

---

# 検索結果の可視化

```
pixi run python visualize_search.py
```

表示内容

- 赤：検索クエリ
- 青：検索結果

```
Query      Rank1      Rank2      Rank3 ...
```

Open3D上で横並びに表示されます。

---

# FAISSとは

FAISS（Facebook AI Similarity Search）はMetaが開発した高速近傍探索ライブラリです。

大量の特徴ベクトルから、

- 最近傍検索
- 類似検索
- ベクトル検索

を高速に実行できます。

本章では

```
Embedding
      │
      ▼
FAISS
      │
      ▼
Nearest Neighbor Search
```

を体験します。

---

# 使用したIndex

本章では以下のどちらかを利用します。

## IndexFlatL2

ユークリッド距離の二乗

```
distance = ||x - y||²
```

特徴量同士の距離が近いほど類似していると判断します。

---

## IndexFlatIP

内積

Embeddingを正規化すると

```
Inner Product
    ≒
Cosine Similarity
```

として利用できます。

---

# 学んだこと

- PointNet++を特徴抽出器として利用する方法
- Embeddingの作成
- Embeddingの保存
- FAISSによる高速近傍探索
- 類似点群検索
- Open3Dによる検索結果の可視化

---

# 次のステップ

Embedding検索はRAGやベクトルデータベースの基本技術です。

この技術を発展させることで、

- Point Cloud RAG
- Point Cloud Retrieval
- Shape Search
- 類似3Dモデル検索
- 3Dモデル推薦
- Point Cloud × LLM

などへ応用できます。
