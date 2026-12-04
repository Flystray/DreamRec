# DreamRec three-dataset reproduction

Run these commands from the DreamRec repository root. The experiments used an NVIDIA GPU, Python 3.8.10, PyTorch 2.0.0+cu118, NumPy 1.21.5 and pandas 1.3.5. The three preprocessed splits under `data/` are the inputs.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
suite=experiments/three_datasets
out=runs/comparison
mkdir -p "$out"
for dataset in ks yc zhihu; do
  python -u "$suite/run_comparison_fast.py" --dataset "$dataset" \
    --out "$out/fast-$dataset" > "$out/fast-$dataset.log" || exit
done
for dataset in ks yc zhihu; do
  python -u "$suite/verify_iterative.py" --dataset "$dataset" --dir "$out" \
    > "$out/iterative-$dataset.log" || exit
done
```

The experiment uses DreamRec's official MLP1 configurations. It compares two learning rates, searches the guidance weight on validation HR@20, and retains the selected epoch checkpoints. Each log records metrics in JSON Lines with HR and NDCG represented as fractions.

The fast runner uses CUDA Graphs for repeated training steps. For MLP1 the reverse chain is affine Gaussian conditional on the encoded history, so the runner computes the terminal Gaussian from the full 500- or 2,000-step schedule and samples once. This shortcut applies to the linear MLP1 denoiser. The iterative check evaluates the frozen selected weights by executing the reverse steps. Sampling draws and numerical execution can differ from the upstream CLI.

The evaluator uses the same candidate embedding table, enabled dropout and full 100-row groups as the upstream script. The reference runner `run_comparison.py` exposes the same experiment policy with eager training and iterative sampling.
