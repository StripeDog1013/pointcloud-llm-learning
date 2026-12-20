# 08 Point Cloud RAG

## 概要

本セクションでは、PointNet++・FAISS・Hugging Face Transformersを組み合わせて、**点群データを対象としたRAG（Retrieval-Augmented Generation）** を構築します。

07セクションでは、

```text
Point Cloud
    ↓
Embedding
    ↓
FAISS
    ↓
類似点群検索
```

まで実装しました。

本セクションでは、さらにKnowledge BaseとLLMを組み合わせます。

```text
Point Cloud
    ↓
PointNet++
    ↓
Embedding
    ↓
FAISS
    ↓
類似点群
    ↓
Knowledge Base
    ↓
Prompt
    ↓
LLM
    ↓
自然言語による回答
```

---

## 学習目標

本セクションでは以下を学びます。

* 点群EmbeddingをRAGへ利用する方法
* FAISSをRetrieverとして利用する方法
* 点群検索結果とKnowledge Baseの連携
* RAG用Promptの構築
* Hugging Face TransformersによるローカルLLM推論
* RetrievalとGenerationの統合
* 点群に対する自然言語QA
* 検索結果のOpen3D可視化

---

## フォルダ構成

```text
08_pointcloud_rag/
│
├── knowledge/
│   └── modelnet.json
│
├── src/
│   ├── config.py
│   ├── retriever.py
│   ├── knowledge_base.py
│   ├── prompt_builder.py
│   ├── llm.py
│   ├── rag_pipeline.py
│   ├── query.py
│   ├── test_rag.py
│   └── visualize_result.py
│
└── README.md
```

07・08は [common/modelnet.py](../common/modelnet.py) で学習用とテスト用の点群を順に連結します。特徴抽出には03と同じ [PointNet++](../common/pointnet2.py) を使い、重みと索引のパスを [common/embedding_paths.py](../common/embedding_paths.py) で決めます。

---

## 使用データ

先に [07の手順](../07_pointcloud_embedding_faiss/README.md) でEmbeddingと索引を生成します。この章の `src/config.py` で `DATASET_TYPE`（`modelnet10` または `modelnet40`）、`NORMALIZE_EMBEDDING`、`INDEX_TYPE` を07に揃えてください。

| 参照元 | 使用するファイル |
| --- | --- |
| 02 | `data/ModelNet10/` または `data/ModelNet40/` のデータ |
| 03 | `checkpoints/pointnet2_best_10.pth` または `pointnet2_best_40.pth` |
| 07 | `embeddings/labels.npy`、`embeddings/indices.npy`、`faiss_index/flat_l2.index` または `flat_ip.index` |

点群番号は07と同じく、学習用とテスト用を順に連結したデータの0始まりの番号です。検索には質問対象の点群自身が含まれることがあります。

DatasetはPyTorch Geometricの `ModelNet` を利用し、

```python
points, label = dataset[index]
```

の形式で取得します。

```text
points : (NUM_POINTS, 3)
label  : scalar
```

---

## 使用モデル

点群特徴抽出には、これまで学習したPointNet++を利用します。

通常の分類モデルでは、

```text
Point Cloud
    ↓
PointNet++
    ↓
1024次元特徴
    ↓
全結合層
    ↓
Class
```

となります。

本セクションでは `forward_features()` を呼び出し、分類層へ入る前の特徴量を取得します。

```text
Point Cloud
    ↓
PointNet++
    ↓
1024次元Embedding
```

このEmbeddingをFAISS検索へ利用します。

---

## Embedding Model

[common/embedding_model.py](../common/embedding_model.py) では、PointNet++をEmbedding抽出器としてラップします。

入力

```text
(B, N, 3)
```

出力

```text
(B, 1024)
```

また、EmbeddingはL2正規化できます。

```python
NORMALIZE_EMBEDDING = True
```

正規化したEmbeddingと `IndexFlatIP` を組み合わせることで、コサイン類似度に近い検索が可能になります。

---

## Retriever

`retriever.py` はFAISSを利用して類似点群を検索します。

入力

```text
query_embedding
(1, 1024)
```

出力

```text
RetrievalResult
├── rank
├── faiss_index
├── dataset_index
├── label
├── score
└── metric
```

既定の `flat_l2` はユークリッド距離の二乗で、値が小さいほど近い点群です。`flat_ip` は内積で、値が大きいほど似ています。プロンプトにもこの違いを明記します。

検索の流れ

```text
Query Embedding
      ↓
FAISS
      ↓
Top-K
      ↓
Dataset Index
Label
Similarity Score
```

---

## Knowledge Base

FAISSで取得できる情報は基本的に、

```text
label = 8
```

のような数値です。

そこで `knowledge_base.py` を利用して、

```text
8
 ↓
chair
 ↓
A chair is furniture designed for one person...
```

のように自然言語の知識へ変換します。

同梱の [knowledge/modelnet.json](knowledge/modelnet.json) にModelNet40の全クラスの説明があり、ModelNet10でもそのうちの10クラスを使います。両者のラベル番号は異なり、椅子はModelNet40で8、ModelNet10で2です。

説明文を差し替える場合は、この章の `data/knowledge/modelnet_knowledge10.json` または `data/knowledge/modelnet_knowledge40.json` に対象の全クラスを記載します。該当するファイルがあれば優先して読み込みます。

例

```json
{
  "chair": {
    "description": "A chair is furniture designed for one person to sit on, typically with a seat, backrest, and legs."
  }
}
```

---

## Prompt Builder

`prompt_builder.py` は、

* FAISS検索結果
* Knowledge Base
* 類似度スコア
* ユーザーの質問

をまとめてLLM用Promptを生成します。

例

```text
検索結果

Rank 1
Class: chair
Description: ...
Squared L2 distance (lower is closer): ...

Rank 2
Class: chair
Description: ...

Rank 3
Class: stool
Description: ...

質問:
この点群は何を表していると思いますか？
```

この情報をLLMへ渡します。

---

## LLM

回答生成にはHugging Face Transformersを利用します。

デフォルトモデル

```text
Qwen/Qwen2.5-0.5B-Instruct
```

処理

```text
messages
    ↓
apply_chat_template()
    ↓
input_ids
    ↓
model.generate()
    ↓
decode()
    ↓
回答
```

各コマンドは、この章の `src` ディレクトリで実行します。

LLM単体の動作確認は、

```bash
pixi run python llm.py
```

で実行できます。

---

## RAG Pipeline

`rag_pipeline.py` は各処理を統合します。

```text
Point Cloud
    ↓
create_query_embedding()
    ↓
PointNet++
    ↓
Query Embedding
    ↓
retrieve()
    ↓
FAISS
    ↓
Knowledge Base
    ↓
build_messages()
    ↓
LLM
    ↓
Answer
```

RAGの最終結果は `RAGResult` として返します。

```text
RAGResult
├── answer
├── retrieval_results
├── retrieved_knowledge
└── query_embedding
```

---

## Point Cloud RAGの実行

```bash
pixi run python query.py
```

Dataset Indexを指定します。

```text
Dataset Index (0-xxxx, q=終了): 100
```

続いて質問を入力します。

```text
質問: この点群は何を表している可能性が高いですか？
```

処理の流れ

```text
Dataset Index
      ↓
Point Cloud
      ↓
Embedding
      ↓
FAISS Retrieval
      ↓
Knowledge Base
      ↓
Prompt
      ↓
LLM
      ↓
Answer
```

---

## 出力例

```text
======================================================================
Retrieval
======================================================================

Rank  1 | Class=chair           | Label= 8 | Score=0.037686
Rank  2 | Class=chair           | Label= 8 | Score=0.058795
Rank  3 | Class=stool           | Label=32 | Score=0.116898

======================================================================
LLM Answer
======================================================================

類似点群の上位結果の多くがchairであるため、
この点群は椅子を表している可能性が高いです。
```

---

## 検索結果の可視化

```bash
pixi run python visualize_result.py
```

Open3D上で、

```text
赤 : Query Point Cloud

青 : Retrieval Rank 1
青 : Retrieval Rank 2
青 : Retrieval Rank 3
...
```

のように横並びで表示します。

これにより、

```text
LLMがchairと回答した
        ↓
本当に検索結果もchairに似ているか？
```

を視覚的に確認できます。

---

## RAGとは

RAGは、

```text
Retrieval
+
Generation
```

を組み合わせた仕組みです。

通常のLLMはモデル内部の知識だけで回答します。

```text
Question
   ↓
LLM
   ↓
Answer
```

RAGでは、回答前に外部情報を検索します。

```text
Question
   ↓
Retrieval
   ↓
Relevant Knowledge
   ↓
LLM
   ↓
Answer
```

本セクションでは検索対象が文章ではなく、**点群Embedding**である点が特徴です。

---

## 通常のテキストRAGとの違い

一般的なRAG

```text
Question
   ↓
Text Embedding
   ↓
Vector Search
   ↓
Document
   ↓
LLM
```

Point Cloud RAG

```text
Point Cloud
   ↓
PointNet++ Embedding
   ↓
FAISS
   ↓
Similar Point Clouds
   ↓
Knowledge Base
   ↓
LLM
```

検索の入口が自然言語ではなく3次元点群になります。

---

## 各コンポーネントの役割

| コンポーネント         | 役割                  |
| --------------- | ------------------- |
| PointNet++      | 点群特徴抽出              |
| Embedding Model | 点群をベクトル化            |
| FAISS           | 類似点群検索              |
| Retriever       | FAISS検索結果の整理        |
| Knowledge Base  | ラベルを自然言語知識へ変換       |
| Prompt Builder  | Retrieval結果をPrompt化 |
| Transformers    | LLM推論               |
| RAG Pipeline    | 全処理の統合              |
| Open3D          | Retrieval結果の可視化     |

---

## ここまでの学習とのつながり

```text
02 PointNet Classification
          ↓
03 PointNet++ Classification
          ↓
04 DGCNN Classification
          ↓
05 Point Transformer
          ↓
06 Point Cloud Segmentation
          ↓
07 Point Cloud Embedding + FAISS
          ↓
08 Point Cloud RAG
```

07で学習した

```text
点群
↓
Embedding
↓
Vector Search
```

へ、08では

```text
Knowledge
↓
Prompt
↓
LLM
```

を追加しました。

---

## 本セクションで学んだこと

* 学習済みPointNet++をEmbedding抽出器として利用
* 点群Embeddingによる類似検索
* FAISSをRetrieverとして利用
* Dataset Indexと検索結果の対応
* Knowledge Baseの構築
* Retrieval結果の自然言語化
* Chat Templateを使ったLLM推論
* Point Cloud RAG Pipelineの構築
* Open3Dによる検索根拠の確認

---

## 発展例

今回の実装はシンプルなPoint Cloud RAGですが、発展させることで以下のような用途へ応用できます。

* CAD類似部品検索
* 3Dモデル検索
* 点群QA
* 製造物の形状検索
* 不良品・正常品検索
* LiDARシーン検索
* 設備保全支援
* 3Dモデル推薦
* 点群キャプション生成
* Point Cloud × LLM

また、Knowledge BaseをModelNetの簡単な説明文から、

```text
製品仕様書
設計図情報
部品番号
故障履歴
保守記録
マニュアル
```

などへ置き換えることで、より実践的なRAGへ発展させられます。
