"""11 の設定と共通モジュールの読み込み先。"""

import sys
from pathlib import Path

SECTION = Path(__file__).resolve().parents[1]
sys.path.append(str(SECTION.parent))

OUTPUT_FILE = SECTION / "outputs/agent.json"
DEFAULT_QUESTION = "形状と大きさを調べ、似た点群を探してください。"
MAX_STEPS = 5
VOXEL_SIZE = 0.1
