from pathlib import Path

import pytest
import torch

from nets.attention_model import AttentionModel, set_decode_type
from problems.mtsp.problem_mtsp import MTSP


# 仓库根目录用于定位随源码提供的验证数据，避免测试依赖当前工作目录。
REPOSITORY_ROOT = Path(__file__).resolve().parents[1]


def test_packaged_mtsp_dataset_can_be_loaded():
    """验证压缩包中的 mTSP 数据可以加载；输入为固定数据路径，输出为数据规模与张量形状断言。"""
    dataset_path = REPOSITORY_ROOT / "data" / "mtsp" / "mtsp50_test_seed3333.pkl"
    dataset = MTSP.make_dataset(filename=str(dataset_path), num_samples=4)

    assert len(dataset) == 4
    assert dataset[0].shape == (50, 2)
    assert torch.isfinite(dataset[0]).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="论文训练主路径依赖 CUDA")
def test_mtsp_model_forward_on_cuda():
    """验证 mTSP 模型的 CUDA 前向主路径；输入为小型随机实例，输出为有限的代价、似然与路径。"""
    torch.manual_seed(3333)
    device = torch.device("cuda:0")

    # 使用小维度和单层编码器降低冒烟测试的显存与耗时，同时保留完整解码逻辑。
    agent_count = 2
    model = AttentionModel(
        embedding_dim=32,
        hidden_dim=32,
        problem=MTSP,
        agent_num=agent_count,
        n_encode_layers=1,
    ).to(device)
    model.agent_per = torch.arange(agent_count, device=device).unsqueeze(0)
    set_decode_type(model, "greedy")

    instances = torch.rand(2, 7, 2, device=device)
    with torch.no_grad():
        makespan, log_likelihood, route = model(instances, return_pi=True)

    assert makespan.shape == (2, 1)
    assert log_likelihood.shape == route.shape
    assert torch.isfinite(makespan).all()
    assert torch.isfinite(log_likelihood).all()
