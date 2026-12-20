"""Open3Dサンプルの入出力先と処理パラメータ。"""

import sys
from pathlib import Path

SECTION = Path(__file__).resolve().parents[1]
sys.path.append(str(SECTION.parent))

DATA_DIR = SECTION / "data"
OUTPUT_DIR = SECTION / "outputs"
SAMPLE_PATH = DATA_DIR / "bun000.ply"

# Voxel Down Samplingサイズ
VOXEL_SIZE = 0.005

# 法線推定時の探索半径
NORMAL_RADIUS = 0.10

# 法線推定時の近傍点数
MAX_NN = 30
