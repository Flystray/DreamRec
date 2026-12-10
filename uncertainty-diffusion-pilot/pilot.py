import argparse
import hashlib
import itertools
import json
import math
import platform
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F


K = 20
STEPS = 100
GROUPS = ("low", "mid", "high")


@dataclass(frozen=True)
class Setting:
    steps: int = 10
    samples: int = 3
    guidance: float = 1.0
    eta: float = 0.0

    @property
    def key(self):
        return f"t{self.steps}_m{self.samples}_g{self.guidance:g}_e{self.eta:g}"

    @property
    def nfe(self):
        return self.steps * self.samples * (1 if self.guidance == 1 else 2)


def grid():
    yield from (Setting(samples=m) for m in (1, 3, 5, 10, 20))
    yield from (Setting(steps=t) for t in (5, 15, 20, 50))
    yield from (Setting(guidance=g) for g in (0.5, 2.0, 3.0))
    yield from (Setting(eta=e) for e in (0.5, 1.0))


def report_event(**fields):
    print(json.dumps(fields, allow_nan=False), flush=True)


def load_data(path, device):
    files = {name: path / f"{name}_data.df" for name in ("train", "val", "test")}
    files["stats"] = path / "data_statis.df"
    hashes = {}
    for name, file in files.items():
        with file.open("rb") as stream:
            digest = hashlib.sha256()
            for block in iter(lambda: stream.read(1 << 20), b""):
                digest.update(block)
        hashes[name] = digest.hexdigest()
    stats = pd.read_pickle(files.pop("stats")).iloc[0]
    items, width = int(stats.item_num), int(stats.seq_size)
    splits = {}
    audit = {}
    for name, file in files.items():
        frame = pd.read_pickle(file)
        seq = np.stack(frame.seq.to_numpy()).astype(np.int64)
        target = frame["next"].to_numpy(dtype=np.int64)
        lengths = (seq != items).sum(axis=1)
        if (
            seq.shape != (len(target), width) or seq.min() < 0 or seq.max() > items
            or target.min() < 0 or target.max() >= items
            or not np.array_equal(seq != items, np.arange(width) < lengths[:, None])
        ):
            raise ValueError(f"Unexpected item IDs or padding in {file}")
        audit[name] = {
            "rows": len(target),
            "empty_prefixes": int((lengths == 0).sum()),
            "incorrect_stored_lengths": int((lengths != frame.len_seq.to_numpy()).sum()),
        }
        splits[name] = tuple(torch.as_tensor(a, device=device) for a in (seq, target, lengths))
    return splits, items, {"files_sha256": hashes, "items": items, "width": width, "splits": audit}


class Predictor(nn.Module):
    def __init__(self, items, dim):
        super().__init__()
        self.embedding = nn.Embedding(items + 1, dim, padding_idx=items)
        self.gru = nn.GRU(dim, dim, batch_first=True)
        self.norm = nn.LayerNorm(dim)
        self.bias = nn.Parameter(torch.zeros(items))
        self.dropout = nn.Dropout(0.1)
        nn.init.normal_(self.embedding.weight[:-1], std=0.1)

    def code(self, seq, lengths):
        hidden, _ = self.gru(self.dropout(self.embedding(seq)))
        last = hidden[torch.arange(len(seq), device=seq.device), (lengths - 1).clamp_min(0)]
        return self.norm(last)

    def forward(self, seq, lengths):
        return F.linear(self.dropout(self.code(seq, lengths)), self.embedding.weight[:-1], self.bias)


class Diffusion(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.time = nn.Embedding(STEPS, dim)
        self.layers = nn.Sequential(
            nn.Linear(3 * dim, 2 * dim), nn.SiLU(),
            nn.Linear(2 * dim, 2 * dim), nn.SiLU(), nn.Linear(2 * dim, dim),
        )
        time_axis = torch.arange(1, STEPS + 1) / STEPS
        cosine = torch.cos((time_axis + 0.008) / 1.008 * math.pi / 2).square()
        self.register_buffer("alpha", (cosine / math.cos(0.008 / 1.008 * math.pi / 2)**2).clamp(1e-5, 1))

    def forward(self, x, code, step):
        return self.layers(torch.cat((x, code, self.time(step)), dim=-1))


def train_predictor(model, data, monitor, args):
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    seq, target, lengths = data
    best_loss, best_state, best_epoch = math.inf, None, None
    for epoch in range(1, args.pred_epochs + 1):
        model.train()
        for rows in torch.randperm(len(seq), device=seq.device).split(args.batch):
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(seq[rows], lengths[rows]), target[rows])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
        model.eval()
        val_seq, val_target, val_lengths = monitor
        with torch.no_grad():
            val_loss = sum(
                F.cross_entropy(model(x, l), y, reduction="sum").item()
                for x, y, l in zip(val_seq.split(args.batch), val_target.split(args.batch), val_lengths.split(args.batch))
            ) / len(val_target)
        if val_loss < best_loss:
            best_loss, best_epoch = val_loss, epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        report_event(phase="predictor", epoch=epoch, val_nll=val_loss)
    model.load_state_dict(best_state)
    return best_epoch


@torch.no_grad()
def encode(model, data, batch):
    seq, _, lengths = data
    return torch.cat([model.code(x, l) for x, l in zip(seq.split(batch), lengths.split(batch))])


@torch.no_grad()
def predict_logits(model, data, batch):
    seq, _, lengths = data
    return torch.cat([model(x, l) for x, l in zip(seq.split(batch), lengths.split(batch))])


def fit_temperature(logits, target):
    log_temperature = torch.zeros((), device=logits.device, requires_grad=True)
    optimizer = torch.optim.LBFGS([log_temperature], max_iter=30, line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        loss = F.cross_entropy(logits / log_temperature.clamp(-3, 3).exp(), target)
        loss.backward()
        return loss

    optimizer.step(closure)
    return float(log_temperature.detach().clamp(-3, 3).exp())


def ranking(logits, target):
    top = logits.topk(K, dim=-1).indices
    matches = top.eq(target[:, None])
    ranks = torch.where(matches, torch.arange(1, K + 1, device=top.device), K + 1).min(dim=-1).values
    return ranks, top


def calibration(confidence, correct):
    bins = np.minimum((confidence * 15).astype(int), 14)
    ece = sum(
        abs(confidence[bins == b].mean() - correct[bins == b].mean()) * (bins == b).mean()
        for b in np.unique(bins)
    )
    return float(ece)


@torch.no_grad()
def predictor_metrics(model, codes, target, temperature, batch):
    columns = {name: [] for name in ("entropy", "nll", "nll_raw", "confidence", "confidence_raw", "brier", "ranks", "top")}
    for code, y in zip(codes.split(batch), target.split(batch)):
        logits = F.linear(code, model.embedding.weight[:-1], model.bias)
        raw = logits.log_softmax(dim=1)
        logp = (logits / temperature).log_softmax(dim=1)
        p = logp.exp()
        ranks, top = ranking(logits, y)
        values = dict(
            entropy=-(p * logp).sum(1) / math.log(p.shape[1]),
            nll=-logp.gather(1, y[:, None]).squeeze(1),
            nll_raw=-raw.gather(1, y[:, None]).squeeze(1),
            confidence=p.amax(1), confidence_raw=raw.amax(1).exp(),
            brier=1 + p.square().sum(1) - 2 * p.gather(1, y[:, None]).squeeze(1),
            ranks=ranks, top=top,
        )
        for name, value in values.items():
            columns[name].append(value.cpu().numpy())
    return {name: np.concatenate(values) for name, values in columns.items()}


def retriever(x, unit_items):
    return 15 * F.linear(F.normalize(x, dim=-1), unit_items)


@torch.no_grad()
def sample(model, code, setting, seed):
    batch, dim = code.shape
    device = code.device
    generator = torch.Generator(device=device).manual_seed(seed)
    # Draw in sample-major order so increasing M preserves the earlier candidates.
    shape = (setting.samples, batch, dim)
    x = torch.randn(shape, generator=generator, device=device).flatten(0, 1)
    h = code.repeat(setting.samples, 1)
    null = torch.zeros_like(h)
    steps = np.rint(np.linspace(len(model.alpha) - 1, 0, setting.steps)).astype(int).tolist()
    for current, following in zip(steps, steps[1:] + [-1]):
        t = torch.full((len(x),), current, dtype=torch.long, device=device)
        alpha = model.alpha[current]
        if setting.guidance == 1:
            v = model(x, h, t)
        else:
            uncond, cond = model(x.repeat(2, 1), torch.cat((null, h)), t.repeat(2)).chunk(2)
            v = uncond + setting.guidance * (cond - uncond)
        clean = alpha.sqrt() * x - (1 - alpha).sqrt() * v
        if following == -1:
            break
        eps = (1 - alpha).sqrt() * x + alpha.sqrt() * v
        prev = model.alpha[following]
        sigma_sq = setting.eta ** 2 * (1 - prev) / (1 - alpha) * (1 - alpha / prev)
        x = prev.sqrt() * clean + (1 - prev - sigma_sq).clamp_min(0).sqrt() * eps
        if setting.eta:
            noise = torch.randn(shape, generator=generator, device=device).flatten(0, 1)
            x = x + sigma_sq.sqrt() * noise
    return clean.reshape(shape)


@torch.no_grad()
def evaluate_settings(model, codes, target, unit_items, settings, args, noise_seed, score=retriever):
    outputs = {}
    paths = {}
    for setting in settings:
        paths.setdefault((setting.steps, setting.guidance, setting.eta), []).append(setting)
    for (steps, guidance, eta), siblings in paths.items():
        full = Setting(steps, max(s.samples for s in siblings), guidance, eta)
        values = {s.key: ([], []) for s in siblings}
        for index, (code, y) in enumerate(zip(codes.split(args.eval_batch), target.split(args.eval_batch))):
            vectors = sample(model, code, full, noise_seed + index)
            probabilities = score(vectors, unit_items).softmax(dim=-1)
            for s in siblings:
                ranks, top = ranking(probabilities[:s.samples].mean(0), y)
                values[s.key][0].append(ranks.cpu().numpy())
                values[s.key][1].append(top.cpu().numpy().astype(np.int32))
        outputs.update({key: tuple(np.concatenate(a) for a in arrays) for key, arrays in values.items()})
        report_event(phase="sampling", settings=[s.key for s in siblings], rows=len(target))
    return outputs


def train_diffusion(model, codes, target, vectors, unit_items, monitor, args):
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    best_score, best_state, best_epoch = -math.inf, None, None
    for epoch in range(1, args.diff_epochs + 1):
        model.train()
        losses = torch.zeros((), device=codes.device)
        for rows in torch.randperm(len(codes), device=codes.device).split(args.batch):
            h, y = codes[rows], target[rows]
            clean = vectors[y]
            t = torch.randint(STEPS, (len(rows),), device=codes.device)
            alpha = model.alpha[t, None]
            a, b = alpha.sqrt(), (1 - alpha).sqrt()
            noise = torch.randn_like(clean)
            keep = torch.rand((len(rows), 1), device=codes.device) >= 0.15
            x = a * clean + b * noise
            v = model(x, h * keep, t)
            estimate = a * x - b * v
            loss = F.mse_loss(v, a * noise - b * clean) + 0.2 * F.cross_entropy(retriever(estimate, unit_items), y)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            losses += loss.detach() * len(rows)
        row = dict(phase="diffusion", epoch=epoch, loss=float(losses / len(codes)))
        if epoch % 2 == 0 or epoch == args.diff_epochs:
            model.eval()
            fixed = Setting()
            ranks, _ = evaluate_settings(model, *monitor, unit_items, [fixed], args, noise_seed=args.seed + 17)[fixed.key]
            score = ndcg(ranks).mean()
            row["val_ndcg20"] = float(score)
            if score > best_score:
                best_score, best_epoch = score, epoch
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        report_event(**row)
    model.load_state_dict(best_state)
    return best_epoch


def ndcg(ranks):
    return np.where(ranks <= K, 1 / np.log2(ranks + 1), 0)


def measures(ranks, top=None, items=None, unit_items=None):
    values = {"rows": len(ranks), "hr10": float((ranks <= 10).mean()),
              "ndcg10": float(np.where(ranks <= 10, ndcg(ranks), 0).mean()),
              "hr20": float((ranks <= K).mean()), "ndcg20": float(ndcg(ranks).mean())}
    if top is not None:
        values["coverage20"] = float(len(np.unique(top)) / items)
        # Average all pairwise cosine distances using the squared norm of the sum.
        total = sum(K * len(t) - np.square(unit_items[t].sum(axis=1)).sum(axis=1).sum() + K * (K - 1) * len(t)
                    for t in np.array_split(top, max(1, math.ceil(len(top) / 2048))))
        values["ild20"] = float(total / (len(top) * K * (K - 1)))
    return values


def group_scores(ranks, groups):
    return {name: measures(ranks[groups == i]) for i, name in enumerate(GROUPS) if (groups == i).any()}


def uncertainty_summary(values, groups, lengths, seen):
    def describe(mask):
        rows = int(mask.sum())
        if not rows:
            return {"rows": 0}
        subset = {name: a[mask] for name, a in values.items() if name != "top"}
        result = measures(subset["ranks"])
        for name in ("entropy", "nll", "nll_raw", "brier"):
            result[name] = float(subset[name].mean())
        for conf in ("confidence", "confidence_raw"):
            result[conf.replace("confidence", "ece")] = calibration(subset[conf], subset["ranks"] == 1)
        result["mean_length"] = float(lengths[mask].mean())
        result["unseen_train_target_fraction"] = float((~seen[mask]).mean())
        return result

    short = (lengths > 0) & (lengths <= 3)
    return {
        "all": describe(np.ones(len(groups), dtype=bool)),
        "groups": {name: describe(groups == index) for index, name in enumerate(GROUPS)},
        "within_length": {
            label: {name: describe(mask & (groups == index)) for index, name in enumerate(GROUPS)}
            for label, mask in (("1-3", short), ("4-9", (lengths >= 4) & (lengths <= 9)), ("10", lengths == 10))
        },
    }


def gather_outputs(outputs, setting_keys, assignment):
    first_ranks, first_top = outputs[setting_keys[0]]
    ranks, top = np.empty_like(first_ranks), np.empty_like(first_top)
    for i, key in enumerate(setting_keys):
        mask = assignment == i
        ranks[mask], top[mask] = outputs[key][0][mask], outputs[key][1][mask]
    return ranks, top


def compare_policies(val, test, val_groups, test_groups, items, unit_items, seed):
    rng = np.random.default_rng(seed)
    policies = {}
    for family, low, fixed, high in (
        ("samples", Setting(samples=1), Setting(), Setting(samples=5)),
        ("steps", Setting(steps=5), Setting(), Setting(steps=15)),
    ):
        permutations = tuple(itertools.permutations((low, fixed, high)))
        best = max(permutations, key=lambda p: ndcg(gather_outputs(val, [s.key for s in p], val_groups)[0]).mean())
        keys = [s.key for s in best]
        costs = np.array([s.nfe for s in best])
        # The random control preserves the exact number of rows assigned to every action.
        test_ranks, test_top = gather_outputs(test, keys, test_groups)
        null_scores = []
        for _ in range(32):
            assignment = rng.permutation(test_groups)
            ranks = np.empty_like(test_ranks)
            for i, key in enumerate(keys):
                mask = assignment == i
                ranks[mask] = test[key][0][mask]
            null_scores.append(measures(ranks))
        adaptive = measures(test_ranks, test_top, items, unit_items)
        random_mean = {metric: float(np.mean([row[metric] for row in null_scores]))
                       for metric in ("hr10", "ndcg10", "hr20", "ndcg20")}
        policies[family] = {
            "val_selected_actions": dict(zip(GROUPS, keys)),
            "val_ndcg20_by_assignment": {
                "/".join(s.key for s in p): float(ndcg(gather_outputs(val, [s.key for s in p], val_groups)[0]).mean())
                for p in permutations
            },
            "test_mean_nfe": float(costs[test_groups].mean()),
            "fixed_actions": fixed.key,
            "fixed_nfe": fixed.nfe,
            "fixed": measures(*test[fixed.key], items, unit_items),
            "adaptive": adaptive,
            "adaptive_groups": group_scores(test_ranks, test_groups),
            "random_same_budget_mean": random_mean,
            "random_same_budget_ndcg20_range": [min(s["ndcg20"] for s in null_scores),
                                                max(s["ndcg20"] for s in null_scores)],
            "adaptive_minus_random_ndcg20": adaptive["ndcg20"] - random_mean["ndcg20"],
        }
    return policies


@torch.no_grad()
def benchmark(model, codes, unit_items, settings, repeats=7):
    result = {}
    for size in (1, min(len(codes), 128)):
        code = codes[:size]
        for setting in settings:
            durations = []
            for rep in range(repeats + 2):
                torch.cuda.synchronize()
                start = time.perf_counter()
                prediction = sample(model, code, setting, 80200 + rep)
                retriever(prediction, unit_items).softmax(-1).mean(0).topk(K)
                torch.cuda.synchronize()
                if rep >= 2:
                    durations.append((time.perf_counter() - start) * 1000)
            result[f"batch{size}/{setting.key}"] = {
                "median_ms_per_batch": float(np.median(durations)),
                "min_ms_per_batch": float(min(durations)),
            }
    return result


def take(data, rows):
    return tuple(array[rows] for array in data)


def run(args):
    device = torch.device("cuda")
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    splits, items, audit = load_data(args.data_root / args.dataset, device)
    train, val, test = (splits[k] for k in ("train", "val", "test"))
    val_order = torch.as_tensor(np.random.default_rng(7117).permutation(len(val[0])), device=device)
    monitor, cal, select = (take(val, rows) for rows in val_order.tensor_split(3))
    args.output.mkdir(parents=True, exist_ok=False)
    report_event(phase="setup", dataset=args.dataset, seed=args.seed, rows=audit["splits"],
                 device=torch.cuda.get_device_name(), val_partitions=[len(s[0]) for s in (monitor, cal, select)])

    predictor = Predictor(items, args.dim).to(device)
    pred_epoch = train_predictor(predictor, train, monitor, args)
    temperature = fit_temperature(predict_logits(predictor, cal, args.batch), cal[1])
    codes = [encode(predictor, data, args.batch) for data in (train, monitor, select, test)]
    selection = predictor_metrics(predictor, codes[2], select[1], temperature, args.eval_batch)
    test_pred = predictor_metrics(predictor, codes[3], test[1], temperature, args.eval_batch)
    thresholds = np.quantile(selection["entropy"], (1 / 3, 2 / 3))
    val_groups, test_groups = (np.searchsorted(thresholds, a["entropy"], side="right") for a in (selection, test_pred))
    seen = torch.bincount(train[1], minlength=items)[test[1]].cpu().numpy() > 0
    uncertainty = uncertainty_summary(test_pred, test_groups, test[2].cpu().numpy(), seen)
    unit_items = F.normalize(predictor.embedding.weight[:-1].detach(), dim=-1)
    vectors = unit_items * math.sqrt(args.dim)
    diffusion = Diffusion(args.dim).to(device)
    diff_epoch = train_diffusion(diffusion, codes[0], train[1], vectors, unit_items,
                                 (codes[1][:2048], monitor[1][:2048]), args)
    torch.save({"predictor": predictor.state_dict(), "diffusion": diffusion.state_dict(),
                "temperature": temperature, "thresholds": thresholds.tolist()}, args.output / "models.pt")
    settings = list(grid())
    val_results = evaluate_settings(diffusion, codes[2], select[1], unit_items, settings, args, args.seed + 50000)
    test_results = evaluate_settings(diffusion, codes[3], test[1], unit_items, settings, args, args.seed + 90000)
    item_array = unit_items.cpu().numpy()
    fixed = {}
    for s in settings:
        ranks, top = test_results[s.key]
        fixed[s.key] = {
            "nfe": s.nfe, "steps": s.steps, "samples": s.samples, "guidance": s.guidance, "eta": s.eta,
            "val_ndcg20": float(ndcg(val_results[s.key][0]).mean()),
            "test": measures(ranks, top, items, item_array), "groups": group_scores(ranks, test_groups),
        }
    best = max(fixed, key=lambda key: fixed[key]["val_ndcg20"])
    policies = compare_policies(val_results, test_results, val_groups, test_groups, items, item_array, args.seed + 3000)
    arrays = {key: value[0] for key, value in test_results.items()}
    np.savez_compressed(args.output / "test_ranks.npz", **arrays, group=test_groups,
                        entropy=test_pred["entropy"], length=test[2].cpu().numpy(),
                        predictor_rank=test_pred["ranks"])
    result = {
        "args": vars(args), "runtime": {"python": platform.python_version(), "torch": torch.__version__,
                                        "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(),
                                        "pandas": pd.__version__, "numpy": np.__version__},
        "data": audit, "predictor_epoch": pred_epoch, "diffusion_epoch": diff_epoch,
        "temperature": temperature, "entropy_thresholds": thresholds.tolist(),
        "val_partitions": [len(s[0]) for s in (monitor, cal, select)],
        "uncertainty": uncertainty, "predictor": measures(test_pred["ranks"], test_pred["top"], items, item_array),
        "fixed": fixed, "val_best_fixed": best, "policies": policies,
        "latency": benchmark(diffusion, codes[3], unit_items, [
            Setting(samples=1), Setting(), Setting(samples=5), Setting(steps=5), Setting(steps=15),
        ]),
    }
    path = args.output / "result.json"
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(result, indent=2, default=str, allow_nan=False), encoding="utf-8")
    temp.replace(path)
    report_event(phase="complete", dataset=args.dataset, seed=args.seed, result=str(path), best_fixed=best)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--data-root", type=Path, required=True)
    cli.add_argument("--dataset", choices=("zhihu", "yc", "ks"), required=True)
    cli.add_argument("--seed", type=int, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--dim", type=int, default=64)
    cli.add_argument("--batch", type=int, default=512)
    cli.add_argument("--eval-batch", type=int, default=128)
    cli.add_argument("--pred-epochs", type=int, default=10)
    cli.add_argument("--diff-epochs", type=int, default=12)
    run(cli.parse_args())
