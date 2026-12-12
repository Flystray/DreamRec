# Zhihu 差距复测运行说明

从 DreamRec 仓库根目录运行。诊断脚本复用 `experiments/three_datasets/run_comparison_fast.py`，并读取工作目录下的三套官方数据文件。需要 CUDA 版 PyTorch，实测环境为 Python 3.8.10、PyTorch 2.0.0+cu118、pandas 1.3.5、NumPy 1.21.5。

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
scripts=experiments/three_datasets
out=runs/zhihu-diagnosis
mkdir -p "$out"
python -u "$scripts/diagnose_zhihu.py" --helper-dir "$scripts" --out "$out/smoke" --smoke
python -u "$scripts/diagnose_zhihu.py" --helper-dir "$scripts" --out "$out/weights" > "$out/diagnosis.jsonl"
python -u "$scripts/diagnose_embedding_norms.py" --helper-dir "$scripts" --weights "$out/weights" > "$out/norms.jsonl"
```

YooChoose 与 KuaiRec 的固定权重消融需要上一轮保存的 `fast-yc/baseline.pt`、`fast-ks/baseline.pt`。下面命令接受包含这两个目录的父路径。同步后的脚本目录已包含所需的辅助模块。

```bash
prior=runs/comparison-20261204
python -u "$scripts/audit_catalogs.py" --helper-dir "$prior" > "$out/catalog.jsonl"
```

执行原仓库训练的对照命令如下，保留验证和测试结果，训练上限固定为 20 轮。

```bash
python -u DreamRec.py --data zhihu --epoch 20 --timesteps 500 --lr 0.01 \
  --beta_sche linear --w 4 --optimizer adamw --diffuser_type mlp1 \
  --random_seed 100 --cuda 0 > "$out/upstream.log"
```

补充原脚本第 10 轮的权重检查时，用下列启动器在首次验证前保存权重并退出。启动器在内存中增加保存操作，原仓库文件保持原样。

```bash
mkdir -p "$out/stock-checkpoint"
python -u "$scripts/capture_stock.py" "$out/stock-checkpoint/seed100-lr0.01-best.pt" \
  --data zhihu --epoch 10 --timesteps 500 --lr 0.01 --beta_sche linear \
  --w 4 --optimizer adamw --diffuser_type mlp1 --random_seed 100 --cuda 0
python -u -c 'import sys; sys.path.insert(0,sys.argv.pop(1)); import diagnose_embedding_norms as d; d.SEEDS=(100,); d.main()' \
  "$scripts" --helper-dir "$scripts" --weights "$out/stock-checkpoint" > "$out/stock-norms.jsonl"
```
