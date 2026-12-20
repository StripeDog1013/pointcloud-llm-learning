import check_python
import check_torch
import check_open3d
import check_torch_geometric
import check_transformers
import check_trimesh

from common.run_utils import run_steps, timer
from common.utils import print_header


@timer
def main():
    print_header("Run All Environment Checks")

    run_steps([
        ("check_python", check_python.main),
        ("check_torch", check_torch.main),
        ("check_open3d", check_open3d.main),
        ("check_torch_geometric", check_torch_geometric.main),
        ("check_transformers", check_transformers.main),
        ("check_trimesh", check_trimesh.main),
    ])

    print_header("All Checks Finished")


if __name__ == "__main__":
    main()
