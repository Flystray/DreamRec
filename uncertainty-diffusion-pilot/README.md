# 下一物品扩散采样实验

目录包含训练、采样配置对照、冻结 DreamRec 权重的复核和结果汇总脚本。训练使用 DreamRec 的已预处理数据。

## 环境与命令

已验证环境为 Linux、单张 NVIDIA GPU、Python 3.8.10、PyTorch 2.0.0+cu118、pandas 1.3.5、NumPy 1.21.5。输入为可信的 pandas pickle。每个数据集目录需要 `data_statis.df`、`train_data.df`、`val_data.df` 和 `test_data.df`。

```bash
cd uncertainty-diffusion-pilot
export PYTHON=/root/miniconda3/bin/python
export DATA_ROOT=/home/DreamRec/data
bash run_suite.sh zhihu:17       # 单组
bash run_suite.sh zhihu:29 zhihu:53 yc:17 yc:29 yc:53
"$PYTHON" summarize.py --runs runs --output reports/汇总表.md
```

`bash run_suite.sh` 在全新输出目录内运行完整的六组实验。每组写入唯一的 `runs/<数据集>-<种子>/` 和 `logs/<数据集>-<种子>.log`，输出存在时退出。使用 `RUN_TIMEOUT` 可覆盖单组默认的 1,800 秒硬超时。

冻结权重复核需要 DreamRec 代码及匹配其调度的 `fast-zhihu/baseline.pt` 和 `fast-yc/baseline.pt`。脚本复用已完成的六组运行中的直接预测器。DreamRec 源码与之前训练权重的生成方式见下方链接。两份权重应分别为 500 步 linear（Zhihu）和 500 步 exp（YooChoose）的 MLP1。

```bash
export DREAMREC_ROOT=/home/DreamRec
export CHECKPOINT_ROOT="$DREAMREC_ROOT/runs/comparison-20261204"
bash run_dreamrec_check.sh
"$PYTHON" summarize.py --runs runs --output reports/汇总表.md
```

## 输出

| 文件 | 内容 |
| --- | --- |
| `runs/*/result.json` | 参数、输入文件 SHA-256、分组与固定配置指标、预算和验证集选参 |
| `runs/*/test_ranks.npz` | 按测试文件行序保存的各配置目标名次，21 表示未进前 20 |
| `runs/{zhihu,yc}-*/models.pt` | 原型权重、校准温度、分组阈值 |
| `logs/*.log` 和 `logs/*.exit` | 逐轮记录、采样进度和每次运行的退出码 |

[DreamRec 源码](https://github.com/YangZhengyi98/DreamRec/tree/454133ca0dba08da09af3ef378acf44eebd2a914) · [训练权重所用的复现脚本](https://github.com/Flystray/DreamRec/commit/52324284973bc6ba8e29413cb8c5e92c530c0a49)

## 训练逐步引导网络

`train_guidance.py` 读取已有 GRU、DreamRec 权重及已保存的参考排名。它训练一个修正条件去噪预测的残差 MLP，以及一个根据前缀预测熵和时间步输出引导强度的门控网络。每次同时训练参数规模相同、仅输入时间信息的消融版本。验证 NDCG@20 选择训练轮次。两个版本使用相同的训练批次顺序、加噪样本与推理预算。

```bash
cd /home/uncertainty-diffusion-pilot
for data in zhihu yc; do
  for seed in 17 29 53; do
    /root/miniconda3/bin/python -u train_guidance.py --dataset "$data" --seed "$seed" \
      --output "learned-guidance/$data-$seed"
  done
done
```

每个输出目录含两个适配模块权重、逐行排名与 `result.json`。加载权重时使用同一归档 DreamRec 骨干，以及 JSON 中记录的预测温度和熵标准化参数。运行需要上轮实验对应种子的两个 `runs/` 目录和其中的文件。已有输出会触发退出，以保留此前结果。
