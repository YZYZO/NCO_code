"""UDC 运行环境的独立冒烟测试。"""

import platform
import sys
from pathlib import Path

import networkx
import numpy
import torch
import torch_geometric
from torch_geometric.nn import GCNConv


# 将 UDC 问题定义目录加入搜索路径，用于验证仓库源码能够正常导入。
PROJECT_ROOT = Path(__file__).resolve().parents[1]
UDC_ROOT = PROJECT_ROOT / "UDC"
sys.path.insert(0, str(UDC_ROOT))

from TSProblemDef import get_random_problems  # noqa: E402


def test_versions():
    """验证论文 README 指定的核心版本，输入为空，失败时通过断言输出实际版本。"""
    assert platform.python_version().startswith("3.9."), platform.python_version()
    assert torch.__version__ == "1.12.1+cu116", torch.__version__
    assert torch_geometric.__version__ == "2.4.0", torch_geometric.__version__
    assert numpy.__version__ == "1.22.4", numpy.__version__
    assert networkx.__version__ == "2.6.3", networkx.__version__


def test_cuda_and_pyg():
    """在 GPU 上执行一次 PyG 图卷积，验证 CUDA 与核心图网络算子均可实际计算。"""
    assert torch.cuda.is_available(), "PyTorch 未检测到可用的 CUDA GPU"

    # 三个节点构成双向链，用最小图检查 GCNConv 的 GPU 前向传播。
    node_features = torch.randn(3, 4, device="cuda")
    edge_index = torch.tensor(
        [[0, 1, 1, 2], [1, 0, 2, 1]], dtype=torch.long, device="cuda"
    )
    graph_convolution = GCNConv(4, 2).cuda()
    output = graph_convolution(node_features, edge_index)

    assert output.shape == (3, 2)
    assert output.is_cuda
    assert torch.isfinite(output).all()


def test_problem_generation():
    """生成一批 TSP 随机实例，验证 UDC 源码入口及张量形状。"""
    problems = get_random_problems(batch_size=2, problem_size=100)
    assert problems.shape == (2, 100, 2)
    assert torch.isfinite(problems).all()


def main():
    """依次运行全部冒烟测试，输入为空，成功时输出环境与显卡摘要。"""
    test_versions()
    test_cuda_and_pyg()
    test_problem_generation()

    # 输出复现时最需要保留的运行环境信息。
    print("UDC 环境测试通过")
    print(f"Python: {platform.python_version()}")
    print(f"PyTorch: {torch.__version__}")
    print(f"PyG: {torch_geometric.__version__}")
    print(f"GPU: {torch.cuda.get_device_name(0)}")


if __name__ == "__main__":
    main()
