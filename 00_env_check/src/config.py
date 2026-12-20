"""環境チェックの設定。"""

import sys
from pathlib import Path

SECTION = Path(__file__).resolve().parents[1]
sys.path.append(str(SECTION.parent))
from common.defaults import CUDA_ID

OUTPUT_DIR = SECTION / "outputs"
