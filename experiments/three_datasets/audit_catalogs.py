"""Test evaluation switches at the retained YooChoose and KuaiRec checkpoints."""
import argparse
from pathlib import Path
import sys

import pandas as pd
import torch

from diagnose_zhihu import emit, metrics, summarize


@torch.no_grad()
def check_catalog(core, runner, original, dataset, device):
    steps, schedule, w, lr, *_ = runner.CONFIGS[dataset]
    core.args.beta_sche = schedule
    path = Path("data", dataset)
    stats = pd.read_pickle(path / "data_statis.df").iloc[0]
    model = core.Tenc(64, int(stats["item_num"]), int(stats["seq_size"]), 0.1, "mlp1", device).to(device)
    model.load_state_dict(torch.load(original / f"fast-{dataset}" / "baseline.pt", map_location=device))
    diff = core.diffusion(steps, core.args.beta_start, core.args.beta_end, w)
    runner.move_coefficients(diff, device)
    states, lengths, targets = runner.read_split(path / "test_data.df", device)
    positions = torch.arange(model.state_size, device=device)
    context, offset, root = runner.sampling_matrices(model, diff)
    empty = model.none_embedding(torch.zeros(1, device=device, dtype=torch.long))
    generator = torch.Generator(device=device).manual_seed(3000)
    noise = torch.randn((len(targets), model.hidden_size), generator=generator, device=device) @ root.T
    ids = torch.arange(len(targets), device=device)
    for dropout in (True, False):
        model.train(dropout)
        torch.manual_seed(3100)
        values = {True: [[], []], False: [[], []]}
        for start in range(0, len(targets), 400):
            part = slice(start, start + 400)
            h = runner.encode_history(model, states[part], lengths[part], positions)
            latent = ((1 + w) * h - w * empty) @ context.T + offset + noise[part]
            scores = latent @ model.item_embeddings.weight.T
            for pad, output in values.items():
                candidate = scores if pad else scores[:, :model.item_num]
                ranked = candidate.topk(100, dim=1).indices[:, :20]
                hit, gain = metrics(ranked, targets[part])
                output[0].append(hit)
                output[1].append(gain)
        for pad, value in values.items():
            merged = tuple(torch.cat(v) for v in value)
            for tail in (False, True):
                count = len(targets) if tail else (len(targets) // 100) * 100
                emit("catalog_protocol", dataset=dataset, seed=100, w=w, lr=lr,
                     dropout=dropout, padding=pad, include_tail=tail,
                     **summarize(merged, ids < count))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--helper-dir", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.helper_dir.resolve()))
    import run_comparison_fast as runner
    sys.argv = [sys.argv[0]]
    import DreamRec as core

    device = torch.device("cuda:0")
    core.device = device
    core.extract_axis_1 = runner.gather_history
    core.extract = runner.gather_coefficient
    for dataset in ("yc", "ks"):
        check_catalog(core, runner, args.helper_dir, dataset, device)


if __name__ == "__main__":
    main()
