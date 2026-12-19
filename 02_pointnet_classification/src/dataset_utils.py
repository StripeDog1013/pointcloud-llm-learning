"""点群のサンプリングと正規化。"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[2]))
from common.point_utils import normalize_points_numpy, normalize_points_tensor, sample_points_numpy
