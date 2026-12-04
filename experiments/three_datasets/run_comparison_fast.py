import argparse
import json
from pathlib import Path
import random
import sys
import time

import numpy as np
import pandas as pd
import torch

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))

CONFIGS = {
    "zhihu": (500, "linear", 4, 0.01, 50, 0.005, 30),
    "yc": (500, "exp", 2, 0.001, 100, 0.0005, 40),
    "ks": (2000, "cosine", 2, 0.00005, 50, 0.0001, 30),
}


def read_split(path, device):
    frame = pd.read_pickle(path)
    histories = np.stack(frame["seq"])
    lengths = frame["len_seq"].to_numpy()
    targets = frame["next"].to_numpy()
    for data in (histories, lengths, targets):
        if not np.isfinite(data).all() or not np.equal(data, data.astype(np.int64)).all():
            raise ValueError("Expected finite integer IDs or lengths: " + str(path))
    return tuple(torch.as_tensor(data, dtype=torch.long, device=device)
                 for data in (histories, lengths, targets))


def gather_history(states, last_index):
    # Same row-wise selection as utility.extract_axis_1.
    batch = torch.arange(states.shape[0], device=states.device)
    index = torch.as_tensor(last_index, device=states.device, dtype=torch.long)
    return states[batch, index].unsqueeze(1)


def gather_coefficient(coefficients, step, shape):
    return coefficients.gather(0, step).reshape(
        (step.shape[0],) + (1,) * (len(shape) - 1)
    )


def move_coefficients(diff, device):
    for name, value in vars(diff).items():
        if torch.is_tensor(value):
            setattr(diff, name, value.to(device))


@torch.no_grad()
def evaluate(model, diff, data, weight, seed):
    diff.w = weight
    state, lengths, targets = data
    # Preserve the original evaluator's set of rows and candidate embedding table.
    count = (len(targets) // 100) * 100
    hit, gain = 0.0, 0.0
    with torch.random.fork_rng(devices=[state.device.index]):
        torch.manual_seed(seed)
        for start in range(0, count, 400):
            end = min(start + 400, count)
            scores = model.predict(state[start:end], lengths[start:end], diff)
            ranked = scores.topk(20, dim=1).indices
            found = ranked.eq(targets[start:end, None])
            ranks = torch.arange(2, 22, device=state.device, dtype=torch.float64)
            hit += found.sum().item()
            gain += (found / ranks.log2()).sum().item()
    return {"hr20": hit / count, "ndcg20": gain / count, "rows": count}


def encode_history(model, state, length, positions):
    values = model.item_embeddings(state) + model.positional_embeddings(positions)
    active = state.ne(model.item_num).unsqueeze(-1)
    sequence = model.emb_dropout(values) * active
    query = model.ln_1(sequence)
    attention = model.mh_attn(query, sequence)
    encoded = model.ln_3(model.feed_forward(model.ln_2(attention)) * active)
    return gather_history(encoded, length - 1).squeeze(1)


class GraphTrain:
    def __init__(self, model, optimizer, diff, train, first_indices):
        self.model = model
        self.optimizer = optimizer
        self.diff = diff
        self.train = train
        self.indices = first_indices.clone()
        device = first_indices.device
        self.pos = torch.arange(model.state_size, device=device)
        self.empty = torch.zeros(1, device=device, dtype=torch.long)

    def step(self):
        sequence, length, target = (tensor[self.indices] for tensor in self.train)
        self.optimizer.zero_grad(set_to_none=True)
        x = self.model.cacu_x(target)
        h = encode_history(self.model, sequence, length, self.pos)
        keep = torch.rand((len(self.indices), 1), device=x.device) > 0.1
        h = torch.where(keep, h, self.model.none_embedding(self.empty))
        t = torch.randint(self.diff.timesteps, (len(self.indices),), device=x.device)
        loss, _ = self.diff.p_losses(self.model, x, h, t, loss_type="l2")
        loss.backward()
        self.optimizer.step()
        return loss

    def run(self, batches):
        if not hasattr(self, "graph"):
            worker = torch.cuda.Stream()
            worker.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(worker):
                for idx in batches[:3]:
                    self.indices.copy_(idx)
                    self.step()
            torch.cuda.current_stream().wait_stream(worker)
            self.graph = torch.cuda.CUDAGraph()
            self.optimizer.zero_grad(set_to_none=True)
            with torch.cuda.graph(self.graph):
                self.loss = self.step()
            batches = batches[3:]

        for idx in batches:
            self.indices.copy_(idx)
            self.graph.replay()
        return self.loss


@torch.no_grad()
def sampling_matrices(model, diff):
    # mlp1 is linear in x, condition and the time embedding. For a fixed
    # condition the reverse chain is affine Gaussian at every step.
    linear = model.diffuser[0]
    width = model.hidden_size
    device = linear.weight.device
    t = torch.arange(diff.timesteps, device=device)
    time_feature = model.step_mlp(t)
    weights = linear.weight.detach().cpu().numpy().astype(np.float64)
    wx, wh, wt = np.split(weights, 3, axis=1)
    time_offset = time_feature.cpu().numpy().astype(np.float64) @ wt.T
    time_offset += linear.bias.detach().cpu().numpy()
    a = diff.posterior_mean_coef1.cpu().numpy().astype(np.float64)
    b = diff.posterior_mean_coef2.cpu().numpy().astype(np.float64)
    variance = diff.posterior_variance.cpu().numpy().astype(np.float64)
    identity = np.eye(width)
    cov = identity.copy()
    cond = np.zeros_like(identity)
    offset = np.zeros(width)
    for step in reversed(range(diff.timesteps)):
        matrix = a[step] * wx + b[step] * identity
        cond = matrix @ cond + a[step] * identity
        offset = matrix @ offset + a[step] * time_offset[step]
        cov = matrix @ cov @ matrix.T + variance[step] * identity
    eigs, vectors = np.linalg.eigh((cov + cov.T) * 0.5)
    covariance_root = vectors * np.sqrt(np.maximum(eigs, 0))
    return tuple(torch.as_tensor(x, device=device, dtype=linear.weight.dtype) for x in
                 (cond @ wh, offset, covariance_root))


@torch.no_grad()
def evaluate_closed(model, diff, data, weight, seed):
    context, offset, noise_root = sampling_matrices(model, diff)
    state, lengths, targets = data
    count = (len(targets) // 100) * 100
    predictions = []
    pos = torch.arange(model.state_size, device=state.device)
    empty = model.none_embedding(torch.zeros(1, device=state.device, dtype=torch.long))
    with torch.random.fork_rng(devices=[state.device.index]):
        torch.manual_seed(seed)
        for start in range(0, count, 400):
            end = min(start + 400, count)
            h = encode_history(model, state[start:end], lengths[start:end], pos)
            condition = (1 + weight) * h - weight * empty
            x = condition @ context.T + offset + torch.randn_like(h) @ noise_root.T
            scores = x @ model.item_embeddings.weight.T
            ranked = scores.topk(20, dim=1).indices
            predictions.append(ranked.eq(targets[start:end, None]))
    found = torch.cat(predictions)
    ranks = torch.arange(2, 22, device=state.device, dtype=torch.float64)
    return {"hr20": found.sum().item() / count,
            "ndcg20": (found / ranks.log2()).sum().item() / count, "rows": count}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=CONFIGS, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--quick", action="store_true")
    opt = parser.parse_args()
    steps, schedule, default_w, default_lr, epochs, alternate_lr, alternate_epochs = CONFIGS[opt.dataset]
    sys.argv = [sys.argv[0], "--data", opt.dataset, "--timesteps", str(steps),
                "--beta_sche", schedule, "--random_seed", str(opt.seed)]
    import DreamRec as core

    device = torch.device("cuda:0")
    core.device = device
    core.extract_axis_1 = gather_history
    core.extract = gather_coefficient
    data_dir = ROOT / "data" / opt.dataset
    stats = pd.read_pickle(data_dir / "data_statis.df").iloc[0]
    train = read_split(data_dir / "train_data.df", device)
    val = read_split(data_dir / "val_data.df", device)
    test = read_split(data_dir / "test_data.df", device)
    opt.out.mkdir(parents=True, exist_ok=True)

    def log(event, **values):
        payload = {"event": event, "dataset": opt.dataset, "seed": opt.seed, **values}
        print(json.dumps(payload), flush=True)

    log("setup", torch=torch.__version__, cuda=torch.version.cuda,
        rows=[len(split[2]) for split in (train, val, test)], steps=steps,
        schedule=schedule, batch=256, eval_batch=400, backend="CUDA graph and affine Gaussian sampler", default_w=default_w,
        baseline_epochs=epochs, tuning_candidate_epochs=alternate_epochs)

    def train_candidate(label, lr, num_epochs):
        core.setup_seed(opt.seed)
        sampler = random.Random(opt.seed)
        model = core.Tenc(64, int(stats["item_num"]), int(stats["seq_size"]),
                          0.1, "mlp1", device).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, eps=1e-8, weight_decay=0,
                                      capturable=True, fused=True)
        diff = core.diffusion(steps, core.args.beta_start, core.args.beta_end, default_w)
        move_coefficients(diff, device)
        best = None
        trainer = None
        batch_size = 256
        num_batches = len(train[2]) // batch_size
        for epoch in range(1, num_epochs + 1):
            started = time.perf_counter()
            if opt.quick:
                num_batches = 4
            indices = [sampler.sample(range(len(train[2])), batch_size)
                       for _ in range(num_batches)]
            batches = torch.as_tensor(indices, device=device).unbind()
            if trainer is None:
                trainer = GraphTrain(model, optimizer, diff, train, batches[0])
            loss = trainer.run(batches)
            log("train", candidate=label, epoch=epoch, lr=lr,
                last_batch_loss=loss.item(), seconds=round(time.perf_counter() - started, 2))
            if not opt.quick and (epoch % 10 == 0 or epoch == num_epochs):
                measure = evaluate_closed(model, diff, val, default_w, opt.seed + 1000)
                log("val", candidate=label, epoch=epoch, lr=lr, w=default_w, **measure)
                if best is None or measure["hr20"] > best["hr20"]:
                    best = {"epoch": epoch, "lr": lr, "w": default_w, **measure}
                    torch.save(model.state_dict(), opt.out / (label + ".pt"))
        if opt.quick:
            smoke_data = tuple(t[:100] for t in val)
            log("smoke_metrics", **evaluate_closed(model, diff, smoke_data, default_w, opt.seed + 1000))
            return None
        checkpoint = opt.out / (label + ".pt")
        model.load_state_dict(torch.load(checkpoint, map_location=device))
        return model, diff, best

    baseline = train_candidate("baseline", default_lr, 1 if opt.quick else epochs)
    if opt.quick:
        return

    alternative = train_candidate("alternate_lr", alternate_lr, alternate_epochs)
    candidates = {"baseline": baseline, "alternate_lr": alternative}
    winner = None
    for label, (model, diff, chosen) in candidates.items():
        for weight in (0, 2, 4, 6):
            measure = ({"hr20": chosen["hr20"], "ndcg20": chosen["ndcg20"], "rows": chosen["rows"]}
                       if weight == default_w else evaluate_closed(model, diff, val, weight, opt.seed + 1000))
            trial = {"candidate": label, "epoch": chosen["epoch"],
                     "lr": chosen["lr"], "w": weight, **measure}
            log("tune_val", **trial)
            if winner is None or trial["hr20"] > winner["hr20"]:
                winner = trial

    model, diff, baseline_val = baseline
    baseline_test = evaluate_closed(model, diff, test, default_w, opt.seed + 2000)
    log("baseline_test", epoch=baseline_val["epoch"], lr=default_lr, w=default_w,
        validation_hr20=baseline_val["hr20"], validation_ndcg20=baseline_val["ndcg20"],
        **baseline_test)
    model, diff, _ = candidates[winner["candidate"]]
    tuned_test = evaluate_closed(model, diff, test, winner["w"], opt.seed + 2000)
    log("tuned_test", candidate=winner["candidate"], epoch=winner["epoch"],
        lr=winner["lr"], w=winner["w"], validation_hr20=winner["hr20"],
        validation_ndcg20=winner["ndcg20"], **tuned_test)


if __name__ == "__main__":
    main()
