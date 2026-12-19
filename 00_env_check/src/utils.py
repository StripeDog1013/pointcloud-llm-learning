"""章内の既存のimport名からcommonの関数を使う。"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[2]))
from common.run_utils import run_steps, timer
from common.utils import print_header, print_subheader, print_python_info
