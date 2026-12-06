"""使用官方预训练模型和测试集复现 UDC 的 TSP 推理流程。"""

import argparse
import logging
import os
import sys
from datetime import datetime
from pathlib import Path


# 统一解析源码、官方资源和输出目录，避免依赖启动命令所在位置。
PROJECT_ROOT = Path(__file__).resolve().parent
UDC_ROOT = PROJECT_ROOT / "UDC"
TSP_CODE_ROOT = UDC_ROOT / "TSP-AGNN-ICAM"
OFFICIAL_ASSETS_ROOT = PROJECT_ROOT / "artifacts" / "official"
TSP_MODEL_ROOT = OFFICIAL_ASSETS_ROOT / "Pretrained-models" / "TSP"
TSP_DATA_ROOT = OFFICIAL_ASSETS_ROOT / "Test sets" / "TSP"

sys.path.insert(0, str(TSP_CODE_ROOT))
sys.path.insert(0, str(UDC_ROOT))
sys.path.insert(0, str(PROJECT_ROOT))

from TSPTesterrrc import TSPTester  # noqa: E402
from utils.utils import create_logger  # noqa: E402


def parse_args():
    """解析复现规模参数，输入为命令行，输出为 argparse.Namespace。"""
    parser = argparse.ArgumentParser(description="复现 UDC 的 TSP 预训练模型推理")
    parser.add_argument("--dataset", choices=("tsp500", "tsp1000"), default="tsp1000")
    parser.add_argument("--instances", type=int, default=1, help="测试实例数量")
    parser.add_argument("--batch-size", type=int, default=1, help="每批实例数量")
    parser.add_argument("--aug-factor", type=int, default=1, help="每个实例的候选解数量 alpha")
    parser.add_argument("--iterations", type=int, default=1, help="UDC 迭代优化轮数")
    parser.add_argument("--cuda-device", type=int, default=0, help="CUDA 设备编号")
    return parser.parse_args()


def build_config(args):
    """根据命令行构建模型与测试配置，输入为参数对象，输出为四个配置字典。"""
    # 两个测试集只在节点数量和文件名上不同，预训练模型与子问题规模保持一致。
    dataset_config = {
        "tsp500": (500, "re_generate_test_TSP500_0423_n128.txt"),
        "tsp1000": (1000, "re_generate_test_TSP1000_0423_n128.txt"),
    }
    problem_size, dataset_name = dataset_config[args.dataset]

    env_params = {
        "problem_size_low": problem_size,
        "problem_size_high": problem_size,
        "sub_size": 100,
        "pomo_size": 2,
        "sample_size": 8,
        "optimal": {
            100: 7.7632,
            200: 10.7036,
            500: 16.5215,
            1000: 23.1199,
        },
    }
    model_partition_params = {
        "embedding_dim": 64,
        "depth": 12,
    }
    model_params = {
        "embedding_dim": 128,
        "sqrt_embedding_dim": 128 ** (1 / 2),
        "encoder_layer_num": 6,
        "qkv_dim": 16,
        "head_num": 8,
        "logit_clipping": 10,
        "ff_hidden_dim": 512,
        "eval_type": "argmax",
    }
    tester_params = {
        "use_cuda": True,
        "cuda_device_num": args.cuda_device,
        "model_load": {
            "t_enable": True,
            "t_path": str(TSP_MODEL_ROOT),
            "t_epoch": 460,
            "p_enable": True,
            "p_path": str(TSP_MODEL_ROOT),
            "p_epoch": 460,
        },
        "data_load": str(TSP_DATA_ROOT / dataset_name),
        "test_episodes": args.instances,
        "test_batch_size": args.batch_size,
        "aug_factor": args.aug_factor,
        "max_iterations": args.iterations,
    }
    return env_params, model_params, model_partition_params, tester_params


def calculate_reference_score(node_coords, tours):
    """计算测试文件参考 tour 的平均闭环长度，输入为坐标与访问顺序，输出为浮点路径长度。"""
    # 按参考访问顺序重排坐标，再补上末节点回到首节点的闭环边。
    tours = tours.to(node_coords.device)
    gathering_index = tours.unsqueeze(-1).expand(-1, -1, 2)
    ordered_coords = node_coords.gather(dim=1, index=gathering_index)
    next_coords = ordered_coords.roll(dims=1, shifts=-1)
    route_lengths = ((ordered_coords - next_coords) ** 2).sum(dim=2).sqrt().sum(dim=1)
    return route_lengths.mean().item()


def main():
    """初始化日志并运行 TSP 复现，输入来自命令行，输出为终端和日志中的求解指标。"""
    args = parse_args()
    env_params, model_params, model_partition_params, tester_params = build_config(args)

    # 每次运行使用独立结果目录，避免覆盖已有日志。
    run_name = datetime.now().strftime("%Y%m%d_%H%M%S")
    result_root = PROJECT_ROOT / "results" / f"{args.dataset}_{run_name}"
    create_logger(log_file={"filepath": str(result_root), "filename": "log.txt"})
    logger = logging.getLogger("root")
    logger.info("UDC TSP 复现参数: %s", vars(args))

    # 原始实现会创建相对路径；切换到 TSP 源码目录可保持其内部行为一致。
    os.chdir(TSP_CODE_ROOT)
    tester = TSPTester(
        env_params=env_params,
        model_params=model_params,
        model_p_params=model_partition_params,
        tester_params=tester_params,
    )
    metrics = tester.run()
    reference_score = calculate_reference_score(tester.node_coords, tester.tours)
    gap_percent = (metrics["aug_score"] / reference_score - 1) * 100
    logger.info("参考 tour 平均长度: %.4f", reference_score)
    logger.info("相对参考解 gap: %.4f%%", gap_percent)
    logger.info("结果目录: %s", result_root)


if __name__ == "__main__":
    main()
