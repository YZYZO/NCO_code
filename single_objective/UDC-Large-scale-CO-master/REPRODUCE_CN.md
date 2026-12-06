# UDC 单目标代码复现

## 已配置环境

- Conda 环境：`D:\anaconda3\envs\udc`
- Python：3.9.23
- PyTorch：1.12.1+cu116
- PyTorch Geometric：2.4.0
- NumPy：1.22.4
- NetworkX：2.6.3
- GPU：NVIDIA GeForce RTX 3060 Laptop GPU（6 GB）

如需重新创建环境：

```powershell
cd D:\dev\NCO_code\single_objective\UDC-Large-scale-CO-master
D:\anaconda3\Scripts\conda.exe env create -f environment.yml
```

## 官方资源

官方预训练模型和测试集位于：

```text
artifacts/official/Pretrained-models
artifacts/official/Test sets
```

原始归档：

```text
artifacts/UDC-pretrained-model-and-test-sets.rar
```

归档 SHA-256：

```text
A72CCA5DEF20BA4369A6B6A4DE1904FC70E644B34F8AC9CBCF6B3B1A6351891C
```

## 环境验证

```powershell
cd D:\dev\NCO_code
D:\anaconda3\Scripts\conda.exe run -n udc python -s single_objective\UDC-Large-scale-CO-master\tests\test_environment.py
```

该测试验证指定依赖版本、CUDA 张量、PyG 图卷积和 TSP 随机实例生成。

## TSP 快速复现

默认配置使用 TSP1000、1 个实例、α=1 和 1 轮优化，用于快速确认完整推理链路：

```powershell
cd D:\dev\NCO_code
D:\anaconda3\Scripts\conda.exe run -n udc python -s single_objective\UDC-Large-scale-CO-master\reproduce_tsp.py
```

## TSP 单实例完整复现

下列命令使用 TSP1000、α=50 和源码默认的 251 轮优化：

```powershell
cd D:\dev\NCO_code
D:\anaconda3\Scripts\conda.exe run -n udc python -s single_objective\UDC-Large-scale-CO-master\reproduce_tsp.py --dataset tsp1000 --instances 1 --batch-size 1 --aug-factor 50 --iterations 251
```

本机实测结果：

```text
最终路径长度：23.7338
测试集参考 tour：23.4522
相对参考解 gap：1.2010%
运行时间：约 16.43 分钟
```

完整日志：

```text
results/tsp1000_20261205_124454/log.txt
```

论文使用 RTX 3090 24 GB，并以更大测试批次统计表格结果。本机显存为 6 GB，建议保持 `--batch-size 1`；如需统计整个 128 实例测试集，宜逐实例运行后汇总，避免直接使用论文机器的批大小。

## 可调参数

```text
--dataset       tsp500 或 tsp1000
--instances     本次读取的实例数
--batch-size    GPU 同时处理的实例数
--aug-factor    候选解数量 α
--iterations    UDC 优化轮数
--cuda-device   CUDA 设备编号
```
