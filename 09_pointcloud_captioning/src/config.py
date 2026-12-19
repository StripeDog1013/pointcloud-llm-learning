"""09 の設定と共通モジュールの読み込み先。"""

import sys
from pathlib import Path

SECTION = Path(__file__).resolve().parents[1]
sys.path.append(str(SECTION.parent))

OUTPUT_FILE = SECTION / "outputs/caption.json"
TASK = "この点群の形状候補、点数と各軸の長さを含む短い説明文を書いてください。"
