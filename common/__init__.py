"""共通関数を公開する。環境チェックで未使用のライブラリを読み込まない。"""

from importlib import import_module

_EXPORTS = {
    "device": ("get_device", "get_torch_device", "print_device_info", "seed_everything", "set_seed"),
    "log_utils": ("get_timestamp", "save_json", "load_json"),
    "path_utils": ("create_directory",),
    "point_io": ("load_point_cloud", "save_point_cloud", "print_point_cloud_info"),
    "point_utils": ("normalize_points_numpy", "normalize_points_tensor", "sample_points_numpy"),
    "train_utils": ("calculate_accuracy", "load_checkpoint", "save_checkpoint", "count_parameters"),
    "visualize_utils": ("visualize",),
    "run_utils": ("run_steps",),
}
__all__ = [name for exports in _EXPORTS.values() for name in exports]


def __getattr__(name: str):
    for module, exports in _EXPORTS.items():
        if name in exports:
            value = getattr(import_module(f".{module}", __name__), name)
            globals()[name] = value
            return value
    raise AttributeError(name)
