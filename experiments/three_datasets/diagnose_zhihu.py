"""Paired five-seed Zhihu evaluation and audit of the published splits."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import subprocess
import sys

import numpy as np
import pandas as pd
import torch

SEEDS = (100, 101, 102, 103, 104)
GUIDANCE = (0, 2, 4, 6, 8, 10)
STEPS = 500
BATCH = 256
PHASES = ((0.01, 50), (0.005, 50))


def emit(event, **fields):
    print(json.dumps({"event": event, **fields}, allow_nan=False), flush=True)


def audit_files():
    def git(*args):
        return subprocess.check_output(["git", *args], text=True).strip()

    for dataset in ("yc", "ks", "zhihu"):
        path = Path("data", dataset)
        stats = pd.read_pickle(path / "data_statis.df").iloc[0]
        for filename in ("data_statis.df", "train_data.df", "val_data.df", "test_data.df"):
            file = path / filename
            ref = git("rev-parse", "HEAD:" + file.as_posix())
            actual = git("hash-object", file.as_posix())
            if ref != actual:
                raise ValueError("Data differs from HEAD: " + file.as_posix())
            emit("data_file", dataset=dataset, file=filename,
                 rows=len(pd.read_pickle(file)), item_num=int(stats["item_num"]),
                 sha256=hashlib.sha256(file.read_bytes()).hexdigest(), git_blob=ref)


def metrics(ranked, target):
    found = ranked.eq(target[:, None])
    discounts = torch.arange(2, 22, dtype=torch.float64, device=ranked.device).log2()
    return found.any(dim=1), (found / discounts).sum(dim=1)


def summarize(values, mask):
    hits, gains = values
    count = int(mask.sum().item())
    if count == 0:
        return {"rows": 0, "hr20": None, "ndcg20": None}
    return {"rows": count, "hr20": hits[mask].double().mean().item(),
            "ndcg20": gains[mask].mean().item()}


@torch.no_grad()
def paired_scores(runner, model, diff, data, seen, seed, record_groups=True):
    """Hold the terminal Gaussian draw fixed across all evaluation switches."""
    states, lengths, targets = data
    device = states.device
    rows = len(targets)
    cut = (rows // 100) * 100
    row_ids = torch.arange(rows, device=device)
    active_length = states.ne(model.item_num).sum(1)
    groups = {
        "empty": active_length == 0,
        "short_1_to_3": (active_length >= 1) & (active_length <= 3),
        "long_4_to_10": active_length >= 4,
        "seen": seen[targets],
        "unseen": ~seen[targets],
    }
    context, offset, noise_root = runner.sampling_matrices(model, diff)
    positions = torch.arange(model.state_size, device=device)
    empty = model.none_embedding(torch.zeros(1, device=device, dtype=torch.long))
    generator = torch.Generator(device=device).manual_seed(seed + 2900)
    z = torch.randn((rows, model.hidden_size), generator=generator, device=device) @ noise_root.T
    result = {}
    old_mode = model.training
    with torch.random.fork_rng(devices=[device.index]):
        for dropout in (True, False):
            model.train(dropout)
            torch.manual_seed(seed + 3000)
            embeddings = torch.cat([
                runner.encode_history(model, states[i:i+400], lengths[i:i+400], positions)
                for i in range(0, rows, 400)
            ])
            for w in (4, 0):
                normal = [[], []]
                valid = [[], []]
                for i in range(0, rows, 400):
                    window = slice(i, i + 400)
                    condition = (1 + w) * embeddings[window] - w * empty
                    oracle = condition @ context.T + offset + z[window]
                    scores = oracle @ model.item_embeddings.weight.T
                    for keep_pad, output in ((True, normal), (False, valid)):
                        catalog = scores if keep_pad else scores[:, :model.item_num]
                        ranked = catalog.topk(100, dim=1).indices[:, :20]
                        hit, gain = metrics(ranked, targets[window])
                        output[0].append(hit)
                        output[1].append(gain)
                normal = tuple(torch.cat(x) for x in normal)
                valid = tuple(torch.cat(x) for x in valid)
                for keep_pad, values in ((True, normal), (False, valid)):
                    for tail in (False, True):
                        mask = row_ids < (rows if tail else cut)
                        result[dropout, w, keep_pad, tail] = summarize(values, mask)
                if dropout and record_groups:
                    for label, mask in groups.items():
                        emit("test_group", seed=seed, w=w, group=label,
                             **summarize(normal, mask & (row_ids < cut)))
    model.train(old_mode)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--helper-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    config = parser.parse_args()
    sys.path.insert(0, str(config.helper_dir.resolve()))
    import run_comparison_fast as runner
    sys.argv = [sys.argv[0], "--data", "zhihu", "--timesteps", str(STEPS), "--beta_sche", "linear"]
    import DreamRec as core

    device = torch.device("cuda:0")
    core.device = device
    core.extract_axis_1 = runner.gather_history
    core.extract = runner.gather_coefficient
    data_dir = Path("data", "zhihu")
    stats = pd.read_pickle(data_dir / "data_statis.df").iloc[0]
    item_count = int(stats["item_num"])
    train, val, test = [runner.read_split(data_dir / (name + "_data.df"), device)
                        for name in ("train", "val", "test")]
    seen = torch.zeros(item_count + 1, dtype=torch.bool, device=device)
    seen[train[0]] = True
    seen[train[2]] = True
    emit("setup", torch=torch.__version__, cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(0),
         seeds=SEEDS, batch=BATCH, steps=STEPS, phases=PHASES,
         rows=[len(split[2]) for split in (train, val, test)])
    config.out.mkdir(parents=True, exist_ok=True)

    def load_model():
        return core.Tenc(64, item_count, int(stats["seq_size"]), 0.1, "mlp1", device).to(device)

    def snapshot(model):
        return {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}

    def train_candidate(seed, lr, epochs):
        core.setup_seed(seed)
        model = load_model()
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, eps=1e-8, weight_decay=0,
                                      capturable=True, fused=True)
        diff = core.diffusion(STEPS, core.args.beta_start, core.args.beta_end, 4)
        runner.move_coefficients(diff, device)
        sampler = random.Random(seed)
        per_epoch = 4 if config.smoke else len(train[2]) // BATCH
        graph = None
        best, anchor = None, None
        for epoch in range(1, epochs + 1):
            ids = [sampler.sample(range(len(train[2])), BATCH) for _ in range(per_epoch)]
            batches = torch.as_tensor(ids, device=device).unbind()
            if graph is None:
                graph = runner.GraphTrain(model, optimizer, diff, train, batches[0])
            loss = graph.run(batches).item()
            if epoch % 10 == 0 or config.smoke:
                split = tuple(t[:100] for t in val) if config.smoke else val
                result = runner.evaluate_closed(model, diff, split, 4, seed + 1000)
                emit("validation", seed=seed, lr=lr, epoch=epoch, w=4, loss=loss, **result)
                if best is None or result["hr20"] > best[1]["hr20"]:
                    best = (epoch, result, snapshot(model))
                if epoch == 20 or config.smoke:
                    anchor = snapshot(model)
        return model, diff, best, anchor

    if config.smoke:
        model, diff, _, _ = train_candidate(100, 0.01, 1)
        split = tuple(t[:109] for t in test)
        scores = paired_scores(runner, model, diff, split, seen, 100, record_groups=False)
        assert scores[True, 4, True, False]["rows"] == 100
        assert scores[False, 4, False, True]["rows"] == 109
        assert len(scores) == 16
        emit("smoke_pass")
        return

    audit_files()
    for seed in SEEDS:
        choices = []
        for lr, epochs in PHASES:
            model, diff, (epoch, _, weights), anchor = train_candidate(seed, lr, epochs)
            torch.save(weights, config.out / f"seed{seed}-lr{lr}-best.pt")
            model.load_state_dict(weights)
            for w in GUIDANCE:
                val_score = runner.evaluate_closed(model, diff, val, w, seed + 1000)
                emit("guidance_val", seed=seed, lr=lr, w=w, epoch=epoch, **val_score)
                choices.append((val_score["hr20"], lr, w, epoch, weights))
            if lr == 0.01:
                for w in (4, 0):
                    score = runner.evaluate(model, diff, test, w, seed + 2000)
                    emit("iterative_test", seed=seed, lr=lr, w=w, epoch=epoch, **score)
                scores = paired_scores(runner, model, diff, test, seen, seed)
                for (dropout, w, pad, tail), result in scores.items():
                    emit("protocol_test", seed=seed, lr=lr, epoch=epoch, dropout=dropout,
                         w=w, padding=pad, include_tail=tail, **result)
                model.load_state_dict(anchor)
                for w in (4, 0):
                    score = runner.evaluate_closed(model, diff, test, w, seed + 2000)
                    emit("epoch20_test", seed=seed, lr=lr, epoch=20, w=w, **score)
        _, lr, w, epoch, weights = max(choices, key=lambda item: item[0])
        model.load_state_dict(weights)
        score = runner.evaluate(model, diff, test, w, seed + 2000)
        emit("selected_test", seed=seed, lr=lr, w=w, epoch=epoch, **score)
        emit("seed_complete", seed=seed)


if __name__ == "__main__":
    main()
