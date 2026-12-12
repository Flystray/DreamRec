"""Measure the effect of learned vs untouched embedding norms on Zhihu rank."""
import argparse
from pathlib import Path
import sys

import pandas as pd
import torch

from diagnose_zhihu import SEEDS, emit, metrics, summarize


@torch.no_grad()
def group_scores(runner, model, diff, data, weights, seen, seed, split):
    states, lengths, targets = data
    device = states.device
    count = len(targets) // 100 * 100
    target = targets[:count]
    all_rows = torch.ones(count, dtype=torch.bool, device=device)
    context, offset, root = runner.sampling_matrices(model, diff)
    pos = torch.arange(model.state_size, device=device)
    empty = model.none_embedding(torch.zeros(1, device=device, dtype=torch.long))
    generator = torch.Generator(device=device).manual_seed(seed + 2900)
    noise = torch.randn((count, model.hidden_size), generator=generator, device=device) @ root.T
    outcome = {name: [[], [], 0] for name in weights}
    with torch.random.fork_rng(devices=[device.index]):
        torch.manual_seed(seed + 3000)
        model.train()
        for start in range(0, count, 400):
            part = slice(start, start + 400)
            h = runner.encode_history(model, states[:count][part], lengths[:count][part], pos)
            vector = (5 * h - 4 * empty) @ context.T + offset + noise[part]
            for name, weight in weights.items():
                ranked = (vector @ weight.T).topk(100, dim=1).indices[:, :20]
                hit, gain = metrics(ranked, target[part])
                outcome[name][0].append(hit)
                outcome[name][1].append(gain)
                outcome[name][2] += int((~seen[ranked]).sum().item())
    for name, (hit, gain, cold_slots) in outcome.items():
        result = (torch.cat(hit), torch.cat(gain))
        for group, mask in (("all", all_rows), ("seen", seen[target]), ("unseen", ~seen[target])):
            emit("norm_rank", seed=seed, split=split, protocol=name, group=group,
                 cold_slot_share=cold_slots / (count * 20), **summarize(result, mask))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--helper-dir", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.helper_dir.resolve()))
    import run_comparison_fast as runner
    sys.argv = [sys.argv[0], "--data", "zhihu", "--timesteps", "500", "--beta_sche", "linear"]
    import DreamRec as core

    device = torch.device("cuda:0")
    path = Path("data", "zhihu")
    stats = pd.read_pickle(path / "data_statis.df").iloc[0]
    count = int(stats["item_num"])
    train, val, test = [runner.read_split(path / (name + "_data.df"), device)
                        for name in ("train", "val", "test")]
    seen = torch.zeros(count + 1, dtype=torch.bool, device=device)
    seen[train[0]] = True
    seen[train[2]] = True
    seen = seen[:count]
    for seed in SEEDS:
        core.setup_seed(seed)
        model = core.Tenc(64, count, int(stats["seq_size"]), 0.1, "mlp1", device).to(device)
        initial = model.item_embeddings.weight.detach()[:count].clone()
        model.load_state_dict(torch.load(args.weights / f"seed{seed}-lr0.01-best.pt", map_location=device))
        weight = model.item_embeddings.weight.detach()[:count]
        norm = weight.norm(dim=1)
        norm_seen = norm[seen].median()
        cosine = weight / norm.clamp_min(1e-12)[:, None]
        adjusted = torch.where(seen[:, None], weight, cosine * norm_seen)
        emit("norm_summary", seed=seed, seen=int(seen.sum().item()), unseen=int((~seen).sum().item()),
             initial_seen_median=initial[seen].norm(dim=1).median().item(),
             trained_seen_median=norm_seen.item(), trained_unseen_median=norm[~seen].median().item(),
             unseen_max_abs_change=(weight[~seen] - initial[~seen]).abs().max().item())
        diff = core.diffusion(500, core.args.beta_start, core.args.beta_end, 4)
        runner.move_coefficients(diff, device)
        modes = {"dot": weight, "unseen_norm_matched": adjusted, "cosine": cosine}
        for split, data in (("val", val), ("test", test)):
            group_scores(runner, model, diff, data, modes, seen, seed, split)


if __name__ == "__main__":
    main()
