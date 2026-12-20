import config  # src から common を読み込む
from common.utils import print_header, print_python_info


def main():
    print_header("Check Python Environment")
    print_python_info()


if __name__ == "__main__":
    main()
