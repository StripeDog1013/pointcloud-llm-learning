"""FAISS索引、点群Embedding、ラベル、データ番号の対応を検証する。"""

import numpy as np


def validate_data(embeddings, labels, indices, index, dataset=None):
    if embeddings.ndim != 2 or not embeddings.size or not np.isfinite(embeddings).all():
        raise ValueError("Embeddingは空でない有限値の2次元配列にしてください。")
    if embeddings.shape != (index.ntotal, index.d):
        raise ValueError("FAISS索引とEmbeddingの件数または次元が一致しません。")
    count = len(embeddings)
    if labels.dtype.kind not in "iu" or indices.dtype.kind not in "iu":
        raise ValueError("ラベルとデータ番号には整数配列が必要です。")
    if labels.shape != (count,) or indices.shape != (count,):
        raise ValueError("Embedding、ラベル、データ番号の件数が一致しません。")
    if indices.min() < 0 or (dataset is not None and indices.max() >= len(dataset)):
        raise IndexError("indices.npyに範囲外のデータ番号があります。")
    if labels.min() < 0:
        raise ValueError("labels.npyに負のラベルがあります。")
