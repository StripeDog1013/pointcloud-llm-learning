"""10 の設定と共通モジュールの読み込み先。"""

import sys
from pathlib import Path

SECTION = Path(__file__).resolve().parents[1]
sys.path.append(str(SECTION.parent))

OUTPUT_FILE = SECTION / "outputs/vqa.json"
DEFAULT_QUESTION = "この点群の形状と点数を教えてください。"
