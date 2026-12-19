"""
config.py

プロジェクト共通設定
"""

from pathlib import Path

DATA_DIR = Path(__file__).resolve().parents[1] / "data"

# ------------------------------------------------------------------------------
# GPU設定
# ------------------------------------------------------------------------------

# 使用する論理CUDAデバイスID
CUDA_ID = 0

# CUDA_VISIBLE_DEVICESで指定する物理GPU ID
PHYSICAL_CUDA_ID = 0

# Trueの場合、CUDA_VISIBLE_DEVICESを設定してGPUを固定する
USE_CUDA_VISIBLE_DEVICES = True

# ------------------------------------------------------------------------------
# Point Cloud設定
# ------------------------------------------------------------------------------

# Voxel Down Samplingサイズ
VOXEL_SIZE = 0.005

# 法線推定時の探索半径
NORMAL_RADIUS = 0.10

# 法線推定時の近傍点数
MAX_NN = 30
