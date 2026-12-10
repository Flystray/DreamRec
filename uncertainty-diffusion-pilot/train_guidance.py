"""Train a prefix-entropy controller on top of archived DreamRec weights."""

import argparse
import hashlib
import importlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from check_dreamrec import SCHEDULES, history_codes
from pilot import Predictor, load_data, ranking, measures, group_scores, take


class GuidedDenoiser(nn.Module):
    def __init__(self, base, item_scale):
        super().__init__()
        self.base = base
        self.scale = item_scale
        self.residual = nn.Sequential(nn.Linear(193, 64), nn.SiLU(), nn.Linear(64, 64))
        self.gate = nn.Sequential(nn.Linear(2, 16), nn.SiLU(), nn.Linear(16, 1))
        for last in (self.residual[-1], self.gate[-1]):
            nn.init.zeros_(last.weight)
            nn.init.zeros_(last.bias)

    def forward(self, x, history, z, t):
        phase = t[:, None].float() / 499
        time_code = self.base.step_mlp(t)
        null = self.base.none_embedding.weight.expand_as(history)
        uncond = self.base.diffuser(torch.cat((x, null, time_code), 1))
        cond = self.base.diffuser(torch.cat((x, history, time_code), 1))
        shift = self.residual(torch.cat((F.layer_norm(x, (64,)), history, time_code, phase), 1))
        strength = 0.5 + 5 * self.gate(torch.cat((z[:, None], phase), 1)).sigmoid()
        return uncond + strength * (cond + self.scale * shift - uncond)


@torch.no_grad()
def entropy(predictor, data, temperature, items):
    seq, _, lengths = data
    values = []
    for x, l in zip(seq.split(512), lengths.split(512)):
        logp = (predictor(x, l) / temperature).log_softmax(1)
        values.append(-(logp.exp() * logp).sum(1) / math.log(items))
    return torch.cat(values)


@torch.no_grad()
def evaluate(net, h, z, y, alpha, weights, score_scale, seed):
    ranks = []
    grid = np.rint(np.linspace(499, 0, 10)).astype(int).tolist()
    # Match the archived g=1, T=10 setting, whose M=3 output used the first
    # three of twenty draws. Other archived configurations used three draws.
    for batch, (history, uncertainty, target) in enumerate(zip(h.split(128), z.split(128), y.split(128))):
        generator = torch.Generator(device=h.device).manual_seed(seed + batch)
        x = torch.randn((20, len(history), 64), device=h.device, generator=generator)[:3].flatten(0, 1)
        history, uncertainty = history.repeat(3, 1), uncertainty.repeat(3)
        for i, step in enumerate(grid):
            t = torch.full((len(x),), step, device=h.device, dtype=torch.long)
            clean = net(x, history, uncertainty, t)
            if i + 1 < len(grid):
                a, b = alpha[step], alpha[grid[i + 1]]
                eps = (x - a.sqrt() * clean) / (1 - a).sqrt()
                x = b.sqrt() * clean + (1 - b).sqrt() * eps
        logits = (score_scale * F.linear(clean, weights)).reshape(3, len(target), -1)
        ranks.append(ranking(logits.softmax(-1).mean(0), target)[0].cpu().numpy())
    return np.concatenate(ranks)


def run(args):
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    project = Path(__file__).resolve().parent
    pilot = project / "runs" / f"{args.dataset}-{args.seed}"
    archive = project / "runs" / f"dreamrec-{args.dataset}-{args.seed}"
    reference = json.loads((archive / "result.json").read_text())
    checkpoint = args.dreamrec / "runs/comparison-20261204" / f"fast-{args.dataset}/baseline.pt"
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != reference["checkpoint_sha256"]:
        raise ValueError("DreamRec checkpoint differs from reference")
    sys.path.insert(0, str(args.dreamrec.resolve()))
    argv = sys.argv
    try:
        sys.argv = [argv[0], "--data", args.dataset, "--beta_sche", SCHEDULES[args.dataset]]
        core = importlib.import_module("DreamRec")
    finally:
        sys.argv = argv
    device = torch.device("cuda")
    data, items, audit = load_data(args.dreamrec / "data" / args.dataset, device)
    assert audit == reference["data"]
    order = np.random.default_rng(7117).permutation(len(data["val"][1]))
    monitor = take(data["val"], torch.as_tensor(np.array_split(order, 3)[0], device=device))
    base = core.Tenc(64, items, audit["width"], 0.1, "mlp1", device).to(device).eval()
    base.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    base.requires_grad_(False)
    alpha = core.diffusion(500, core.args.beta_start, core.args.beta_end, 0).alphas_cumprod.to(device)
    weights = base.item_embeddings.weight[:-1].detach()
    coord_scale = weights.norm(dim=1).median().item() / 8
    score_scale = reference["score_scale"]
    predictor = Predictor(items, 64).to(device).eval()
    saved = torch.load(pilot / "models.pt", map_location=device, weights_only=True)
    predictor.load_state_dict(saved["predictor"])
    splits = (data["train"], monitor, data["test"])
    h = [history_codes(base, split, 512) for split in splits]
    raw = [entropy(predictor, split, saved["temperature"], items) for split in splits]
    center, spread = raw[0].mean().item(), raw[0].std().clamp_min(1e-6).item()
    z = [((e - center) / spread).clamp(-4, 4) for e in raw]
    with np.load(archive / "test_ranks.npz") as cached:
        groups = cached["group"]
        official_ranks = {key: cached[key] for key in (reference["val_best_fixed"], "t10_m3_g1_e0")}
    args.output.mkdir(parents=True, exist_ok=False)
    results = {}
    rank_arrays = {}
    for mode in ("time_only", "entropy_time"):
        torch.manual_seed(args.seed)
        net = GuidedDenoiser(base, coord_scale).to(device)
        features = z if mode == "entropy_time" else [torch.zeros_like(x) for x in z]
        params = [p for p in net.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(params, lr=0.001)
        best, history = -1, []
        weight_path = args.output / f"{mode}.pt"
        for epoch in range(1, args.epochs + 1):
            for rows in torch.randperm(len(h[0]), device=device).split(512):
                y = splits[0][1][rows]
                clean = weights[y]
                t = torch.randint(500, (len(rows),), device=device)
                a = alpha[t, None]
                noisy = a.sqrt()*clean + (1-a).sqrt()*torch.randn_like(clean)
                pred = net(noisy, h[0][rows], features[0][rows], t)
                loss = F.cross_entropy(F.linear(pred, weights)*score_scale, y)
                loss = loss + 0.05 * F.mse_loss(pred / coord_scale, clean / coord_scale)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(params, 5)
                optimizer.step()
            val = measures(evaluate(net, h[1], features[1], monitor[1], alpha, weights, score_scale, args.seed+71000))
            history.append(val)
            if val["ndcg20"] > best:
                best, best_epoch = val["ndcg20"], epoch
                torch.save({k: v for k, v in net.state_dict().items() if not k.startswith("base.")}, weight_path)
            print(mode, epoch, val["ndcg20"], flush=True)
        net.load_state_dict(torch.load(weight_path, weights_only=True), strict=False)
        ranks = evaluate(net, h[2], features[2], splits[2][1], alpha, weights, score_scale, args.seed+92000)
        results[mode] = dict(test=measures(ranks), groups=group_scores(ranks, groups), best_epoch=best_epoch,
                             validation=history, trainable_parameters=sum(p.numel() for p in params))
        rank_arrays[mode] = ranks
        if mode == "entropy_time":
            permutation = np.random.default_rng(991).permutation(len(z[2]))
            shuffled = evaluate(net, h[2], z[2][permutation], splits[2][1], alpha, weights, score_scale, args.seed+92000)
            results["shuffled_entropy"] = measures(shuffled)
            rank_arrays["shuffled_entropy"] = shuffled
            with torch.no_grad():
                for i, name in enumerate(("low","mid","high")):
                    feature = z[2][groups == i]
                    results[mode]["groups"][name]["guide_499_250_0"] = [
                        (0.5+5*net.gate(torch.stack((feature, torch.full_like(feature, t/499)),1)).sigmoid()).mean().item()
                        for t in (499,250,0)]
    np.savez_compressed(args.output / "ranks.npz", **rank_arrays, **official_ranks)
    result = dict(dataset=args.dataset, seed=args.seed, data=audit, temperature=saved["temperature"],
                  entropy_center=center, entropy_spread=spread, checkpoint_sha256=reference["checkpoint_sha256"],
                  archive_best=reference["val_best_fixed"], archived={k:measures(v) for k,v in official_ranks.items()},
                  direct=json.loads((pilot/"result.json").read_text())["predictor"], results=results)
    (args.output/"result.json").write_text(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=SCHEDULES, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--dreamrec", type=Path, default=Path("/home/DreamRec"))
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())
