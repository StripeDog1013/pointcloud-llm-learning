"""PyTorchのデバイス選択、使用状況の表示、乱数の初期化。"""

import random

import numpy as np
import torch

if __package__:
    from .defaults import CUDA_ID, RANDOM_SEED
else:  # python common/device.py でも実行できるようにする。
    from defaults import CUDA_ID, RANDOM_SEED


def get_device(cuda_id: int = CUDA_ID, *, verbose: bool = False) -> str:
    """CUDA、MPS、CPUの優先順でデバイスを選ぶ。"""
    if torch.cuda.is_available():
        if not 0 <= cuda_id < torch.cuda.device_count():
            raise ValueError(f"Invalid cuda_id={cuda_id}")
        device = f"cuda:{cuda_id}"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"

    if verbose:
        print("\n=== Device Information ===")
        print(f"Selected Device: {device}")
        if device.startswith("cuda"):
            props = torch.cuda.get_device_properties(cuda_id)
            print(f"GPU Name : {torch.cuda.get_device_name(cuda_id)}")
            print(f"VRAM     : {props.total_memory / 1024**3:.2f} GB")
            print(f"CUDA     : {torch.version.cuda}")
        else:
            print("Apple MPS" if device == "mps" else "CPU")
    return device


def get_torch_device(cuda_id: int = CUDA_ID) -> torch.device:
    return torch.device(get_device(cuda_id))


def print_device_info(cuda_id: int = CUDA_ID) -> None:
    get_device(cuda_id, verbose=True)


def print_gpu_list() -> None:
    if not torch.cuda.is_available():
        print("CUDA not available")
        return

    print("\n=== GPU List ===")
    for i in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(i)
        print(f"[{i}] {torch.cuda.get_device_name(i)} ({props.total_memory / 1024**3:.2f} GB)")


def print_memory_usage(cuda_id: int = CUDA_ID) -> None:
    if not torch.cuda.is_available():
        return
    allocated = torch.cuda.memory_allocated(cuda_id) / 1024**3
    reserved = torch.cuda.memory_reserved(cuda_id) / 1024**3
    print(f"Allocated: {allocated:.2f} GB")
    print(f"Reserved : {reserved:.2f} GB")


def clear_cuda_cache() -> None:
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def seed_everything(seed: int) -> None:
    """Python、NumPy、PyTorchの乱数シードを固定する。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def set_seed(seed: int = RANDOM_SEED) -> None:
    """乱数に加えて、cuDNNの畳み込みも再現可能な設定にする。"""
    seed_everything(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def main() -> None:
    print("\n===== device.py Test =====")
    print_gpu_list()
    print_device_info()
    print("\nTorch Device:")
    print(get_torch_device())
    print("\nMemory Usage:")
    print_memory_usage()
    if torch.cuda.is_available():
        clear_cuda_cache()
        print("\nCUDA cache cleared.")
    set_seed()
    print(f"Seed fixed: {RANDOM_SEED}")
    print("\n===== Test Finished =====")


if __name__ == "__main__":
    main()
