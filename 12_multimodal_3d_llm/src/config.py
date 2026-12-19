"""12 の設定と共通モジュールの読み込み先。"""

import sys
from pathlib import Path

SECTION = Path(__file__).resolve().parents[1]
sys.path.append(str(SECTION.parent))

CHECKPOINT_DIR = SECTION / "checkpoints"
OUTPUT_DIR = SECTION / "outputs"
LOG_DIR = SECTION / "logs"

SEED = 42
DEMO_POINTS = 128
PREFIX_LENGTH = 4
HIDDEN_SIZE = 48
EPOCHS = 18
BATCH_SIZE = 24
LEARNING_RATE = 0.003
MAX_NEW_TOKENS = 32
QUESTIONS = ("この点群を説明してください。", "形状の名前は？")
