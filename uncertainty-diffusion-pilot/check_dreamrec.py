import argparse
import hashlib
import importlib
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from pilot import (
    Predictor, compare_policies, encode, evaluate_settings, grid, group_scores,
    load_data, measures, ndcg, predictor_metrics, report_event, take,
)


SCHEDULES = {"zhihu": "linear", "yc": "exp"}


class DreamRecAdapter(nn.Module):
    def __init__(self, model, alpha):
        super().__init__()
        self.model = model
        self.register_buffer("alpha", alpha)

    def forward(self, x, code, step):
        # The shared sampler accepts v. DreamRec predicts x_0 and has a learned null code.
        h = torch.where(code.eq(0).all(1, keepdim=True), self.model.none_embedding.weight, code)
        clean = self.model(x, h, step)
        alpha = self.alpha[step, None]
        return (alpha.sqrt() * x - clean) / (1 - alpha).sqrt()


@torch.no_grad()
def history_codes(model, data, batch):
    seq, _, lengths = data
    return torch.cat([
        model.cacu_h(x, l.clamp_min(1), 0)
        for x, l in zip(seq.split(batch), lengths.split(batch))
    ])


def run(args):
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda")
    upstream = args.dreamrec.resolve()
    sys.path.insert(0, str(upstream))
    saved_argv = sys.argv
    try:
        sys.argv = [str(upstream / "DreamRec.py"), "--data", args.dataset,
                    "--timesteps", "500", "--beta_sche", SCHEDULES[args.dataset]]
        core = importlib.import_module("DreamRec")
    finally:
        sys.argv = saved_argv
        sys.path.pop(0)

    splits, items, audit = load_data(upstream / "data" / args.dataset, device)
    predictor_info = json.loads((args.pilot_run / "result.json").read_text(encoding="utf-8"))
    if predictor_info["args"]["dataset"] != args.dataset or predictor_info["data"] != audit:
        raise ValueError("Pilot checkpoint and DreamRec evaluation must use the same dataset files")
    predictor_state = torch.load(args.pilot_run / "models.pt", map_location=device, weights_only=True)
    temperature = predictor_state["temperature"]
    thresholds = predictor_state["thresholds"]
    predictor = Predictor(items, predictor_info["args"]["dim"]).to(device).eval()
    predictor.load_state_dict(predictor_state["predictor"])
    val, test = splits["val"], splits["test"]
    val_order = torch.as_tensor(np.random.default_rng(7117).permutation(len(val[0])), device=device)
    select = take(val, val_order.tensor_split(3)[2])
    groups = []
    for data in (select, test):
        values = predictor_metrics(predictor, encode(predictor, data, predictor_info["args"]["batch"]),
                                   data[1], temperature, predictor_info["args"]["eval_batch"])
        groups.append(np.searchsorted(thresholds, values["entropy"], side="right"))
    val_groups, test_groups = groups
    with np.load(args.pilot_run / "test_ranks.npz") as saved:
        if not np.array_equal(test_groups, saved["group"]):
            raise ValueError("Recomputed test groups do not match the pilot")

    model = core.Tenc(64, items, audit["width"], 0.1, "mlp1", device).to(device).eval()
    archive_sha = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    model.load_state_dict(torch.load(args.checkpoint, map_location=device, weights_only=True))
    diffusion = core.diffusion(500, core.args.beta_start, core.args.beta_end, w=0)
    adapter = DreamRecAdapter(model, diffusion.alphas_cumprod.to(device))
    item_weights = model.item_embeddings.weight[:-1].detach()
    unit_items = F.normalize(item_weights, dim=-1).cpu().numpy()
    # A positive scaling preserves single-sample dot-product ranks. Keep the
    # multi-sample probability mixture comparable across very small item norms.
    scale = float(math.sqrt(64) / item_weights.norm(dim=1).median().square())

    def score(vectors, weights):
        return scale * F.linear(vectors, weights)

    args.output.mkdir(parents=True, exist_ok=False)
    settings = list(grid())
    report_event(phase="setup", dataset=args.dataset, seed=args.seed, checkpoint_sha256=archive_sha)
    val_results, test_results = (
        evaluate_settings(adapter, history_codes(model, data, args.eval_batch), data[1],
                          item_weights, settings, args, args.seed + offset, score=score)
        for data, offset in ((select, 71000), (test, 92000))
    )
    fixed = {}
    for setting in settings:
        key = setting.key
        ranks, top = test_results[key]
        fixed[key] = {
            "nfe": setting.nfe, "steps": setting.steps, "samples": setting.samples,
            "guidance": setting.guidance, "eta": setting.eta,
            "val_ndcg20": float(ndcg(val_results[key][0]).mean()),
            "test": measures(ranks, top, items, unit_items), "groups": group_scores(ranks, test_groups),
        }
    best = max(fixed, key=lambda key: fixed[key]["val_ndcg20"])
    result = {
        "args": vars(args), "checkpoint_sha256": archive_sha, "data": audit,
        "score_scale": scale, "val_best_fixed": best, "fixed": fixed,
        "policies": compare_policies(val_results, test_results, val_groups, test_groups,
                                     items, unit_items, args.seed + 3000),
        "val_partitions": predictor_info["val_partitions"], "pilot_run": str(args.pilot_run),
    }
    np.savez_compressed(args.output / "test_ranks.npz", group=test_groups,
                        **{key: value[0] for key, value in test_results.items()})
    tmp = args.output / "result.tmp"
    tmp.write_text(json.dumps(result, indent=2, default=str, allow_nan=False), encoding="utf-8")
    tmp.replace(args.output / "result.json")
    report_event(phase="complete", dataset=args.dataset, seed=args.seed, best_fixed=best)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--dreamrec", type=Path, required=True)
    cli.add_argument("--checkpoint", type=Path, required=True)
    cli.add_argument("--pilot-run", type=Path, required=True)
    cli.add_argument("--dataset", choices=SCHEDULES, required=True)
    cli.add_argument("--seed", type=int, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--eval-batch", type=int, default=128)
    run(cli.parse_args())
