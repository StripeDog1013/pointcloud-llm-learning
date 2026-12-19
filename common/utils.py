"""
utils.py

共通ユーティリティ
"""

import platform
import sys


def print_header(title: str):

    print("=" * 60)
    print(title)
    print("=" * 60)


def print_subheader(title: str):

    print("-" * 60)
    print(title)
    print("-" * 60)


def print_python_info() -> None:
    """Python実行環境を表示する。"""
    print(f"Python Version    : {sys.version}")
    print(f"Python Executable : {sys.executable}")
    print(f"Platform          : {platform.platform()}")
    print(f"Machine           : {platform.machine()}")
    print(f"Processor         : {platform.processor()}")
