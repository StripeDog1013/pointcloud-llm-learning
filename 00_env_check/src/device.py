"""共通のデバイス選択処理を従来のimport名で公開する。"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[2]))
from common.device import (
    clear_cuda_cache,
    get_device,
    get_torch_device,
    main,
    print_device_info,
    print_gpu_list,
    print_memory_usage,
    set_seed,
)


if __name__ == "__main__":
    main()
