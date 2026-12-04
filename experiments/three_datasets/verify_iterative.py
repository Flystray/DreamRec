import argparse
import json
from pathlib import Path
import sys

import pandas as pd
import torch
import run_comparison_fast as runner


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=runner.CONFIGS, required=True)
    parser.add_argument("--dir", type=Path, required=True)
    opt = parser.parse_args()
    path = opt.dir
    steps, schedule, default_w, *_ = runner.CONFIGS[opt.dataset]
    events = [json.loads(line) for line in (path / ("fast-" + opt.dataset + ".log")).read_text().splitlines()
              if line.startswith("{")]
    choices = [event for event in events if event["event"] == "tune_val"]
    winner = max(choices, key=lambda event: event["hr20"])
    baseline = next(event for event in choices
                    if event["candidate"] == "baseline" and event["w"] == default_w)
    seed = winner["seed"]
    sys.argv = [sys.argv[0], "--data", opt.dataset, "--timesteps", str(steps),
                "--beta_sche", schedule, "--random_seed", str(seed)]
    import DreamRec as core

    device = torch.device("cuda:0")
    core.device = device
    core.extract_axis_1 = runner.gather_history
    core.extract = runner.gather_coefficient
    root = Path("data") / opt.dataset
    stats = pd.read_pickle(root / "data_statis.df").iloc[0]
    test = runner.read_split(root / "test_data.df", device)
    for method, chosen in (("baseline", baseline), ("tuned", winner)):
        if method == "tuned" and (chosen["candidate"], chosen["w"]) == (baseline["candidate"], baseline["w"]):
            print(json.dumps(dict(dataset=opt.dataset, method=method, same_as_baseline=True)))
            continue
        model = core.Tenc(64, int(stats["item_num"]), int(stats["seq_size"]),
                          0.1, "mlp1", device).to(device)
        checkpoint = path / ("fast-" + opt.dataset) / (chosen["candidate"] + ".pt")
        model.load_state_dict(torch.load(checkpoint, map_location=device))
        diff = core.diffusion(steps, core.args.beta_start, core.args.beta_end, chosen["w"])
        runner.move_coefficients(diff, device)
        result = runner.evaluate(model, diff, test, chosen["w"], seed + 2000)
        print(json.dumps(dict(dataset=opt.dataset, method=method, candidate=chosen["candidate"],
                              w=chosen["w"], lr=chosen["lr"], epoch=chosen["epoch"], **result)),
              flush=True)


if __name__ == "__main__":
    main()
