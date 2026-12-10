"""Aggregate runs and reconstruct the exact same-budget random control."""

import argparse
import json
from pathlib import Path

import numpy as np


GROUPS = ("low", "mid", "high")


def pp(values):
    values = 100 * np.asarray(values)
    return f"{values.mean():.4f} ± {values.std(ddof=1):.4f}" if len(values) > 1 else f"{values[0]:.4f}"


def avg(values):
    return f"{np.mean(values):.4f}"


def ndcg20(rank):
    return np.where(rank <= 20, 1 / np.log2(rank + 1), 0)


def random_expectation(path, mapping):
    with np.load(path) as arrays:
        groups = arrays["group"]
        fractions = np.bincount(groups, minlength=3) / len(groups)
        return sum(fractions[i] * ndcg20(arrays[mapping[name]]).mean()
                   for i, name in enumerate(GROUPS))


def collect(root):
    collections = {}
    for path in sorted(root.glob("*/result.json")):
        result = json.loads(path.read_text(encoding="utf-8"))
        dataset = result["args"]["dataset"]
        kind = "DreamRec 冻结权重" if "checkpoint_sha256" in result else "轻量原型"
        if path.parent.name == "smoke":
            continue
        if not (path.parent / "test_ranks.npz").is_file():
            raise FileNotFoundError(path.parent / "test_ranks.npz")
        collections.setdefault((kind, dataset), []).append((path.parent, result))
    return collections


def uncertainty_table(runs):
    lines = [
        "| 组 | 平均行数 | 平均熵 | HR@20 (%) | NDCG@20 (%) | NLL | 平均历史长度 | 未见目标比例 (%) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for group in GROUPS:
        rows = [r["uncertainty"]["groups"][group] for r in runs]
        lines.append(
            f"| {group} | {np.mean([x['rows'] for x in rows]):.0f} | {avg([x['entropy'] for x in rows])}"
            f" | {pp([x['hr20'] for x in rows])} | {pp([x['ndcg20'] for x in rows])} | {avg([x['nll'] for x in rows])}"
            f" | {avg([x['mean_length'] for x in rows])} | {pp([x['unseen_train_target_fraction'] for x in rows])} |"
        )
    lines += [
        "",
        "| 指标 | 校准前 | 校准后 |",
        "| --- | ---: | ---: |",
    ]
    all_rows = [r["uncertainty"]["all"] for r in runs]
    for metric in ("nll", "ece"):
        lines.append(f"| {metric.upper()} | {avg([x[metric+'_raw'] for x in all_rows])} | {avg([x[metric] for x in all_rows])} |")
    lines += [
        "",
        "| 历史长度 | 低熵 NDCG@20 (%) | 中熵 NDCG@20 (%) | 高熵 NDCG@20 (%) |",
        "| --- | ---: | ---: | ---: |",
    ]
    for label in ("1-3", "4-9", "10"):
        groups = [r["uncertainty"]["within_length"][label] for r in runs]
        cells = [pp([x[group]["ndcg20"] for x in groups if x[group]["rows"]])
                 if any(x[group]["rows"] for x in groups) else "—" for group in GROUPS]
        lines.append(f"| {label} | {' | '.join(cells)} |")
    return lines


def summary(collections):
    lines = [
        "# 汇总表",
        "",
        "± 后的数值表示种子间的样本标准差。绝对排序指标用百分比，差值用百分点。",
        "基于冻结 DreamRec 的复核使用同一份训练权重，变化来自 GRU 分组和评估噪声。",
        "校准指标来自直接预测器。NLL 使用自然对数，ECE 使用 15 个固定宽度的 top-1 置信度箱。",
        "随机分配期望由相同配置次数精确计算。每条历史获得该配置的边际概率等于该配置在自适应方案中的占比。",
    ]
    for (kind, dataset), entries in sorted(collections.items()):
        runs = [result for _, result in entries]
        lines.extend(["", f"## {kind} · {dataset}", "", f"纳入 {len(runs)} 次运行。", ""])
        if "predictor" in runs[0]:
            lines += uncertainty_table(runs) + [""]
            lines.append(f"直接预测器 HR@20 为 {pp([r['predictor']['hr20'] for r in runs])}%，"
                         f"NDCG@20 为 {pp([r['predictor']['ndcg20'] for r in runs])}%。")
            lines.append("")
        lines += [
            "| 固定配置 | 平均 NFE | HR@20 (%) | NDCG@20 (%) | 低熵 NDCG@20 (%) | 中熵 NDCG@20 (%) | 高熵 NDCG@20 (%) |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for key in runs[0]["fixed"]:
            cells = [r["fixed"][key] for r in runs]
            overall = " | ".join(pp([c["test"][name] for c in cells]) for name in ("hr20", "ndcg20"))
            sub = " | ".join(pp([c["groups"][group]["ndcg20"] for c in cells]) for group in GROUPS)
            lines.append(f"| `{key}` | {cells[0]['nfe']} | {overall} | {sub} |")
        best = [r["fixed"][r["val_best_fixed"]]["test"] for r in runs]
        lines.extend([
            "",
            f"每次运行用验证集选出全体共用的固定配置，测试 HR@20 为 {pp([x['hr20'] for x in best])}%，"
            f"NDCG@20 为 {pp([x['ndcg20'] for x in best])}%。",
            "",
            "| 自适应轴 | 固定 NDCG@20 (%) | 自适应 NDCG@20 (%) | 同预算随机期望 NDCG@20 (%) | 自适应减随机 (pp) | 自适应减固定 (pp) | 自适应 NFE |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ])
        policy_details = []
        for family in ("samples", "steps"):
            controls = [r["policies"][family] for r in runs]
            fixed = [c["fixed"]["ndcg20"] for c in controls]
            adaptive = [c["adaptive"]["ndcg20"] for c in controls]
            random = [random_expectation(path / "test_ranks.npz", c["val_selected_actions"])
                      for (path, _), c in zip(entries, controls)]
            delta = np.asarray(adaptive) - random
            lines.append(f"| {family} | {pp(fixed)} | {pp(adaptive)} | {pp(random)} | {pp(delta)}"
                         f" | {pp(np.asarray(adaptive) - fixed)} | {avg([c['test_mean_nfe'] for c in controls])} |")
            for result, c, d in zip(runs, controls, delta):
                actions = " / ".join(c["val_selected_actions"][group] for group in GROUPS)
                policy_details.append(f"| {family} | {result['args']['seed']} | `{actions}` "
                                      f"| {c['test_mean_nfe']:.3f} | {100*d:+.4f} |")
        lines.extend([
            "",
            "| 自适应轴 | 种子 | 低 / 中 / 高熵配置 | 平均 NFE | 自适应减随机 (pp) |",
            "| --- | ---: | --- | ---: | ---: |",
            *policy_details,
        ])
        lines.extend([
            "",
            "| 自适应轴 | 种子 | 预算内验证最优固定配置 | 固定 NFE | 固定 NDCG@20 (%) | 自适应 NDCG@20 (%) |",
            "| --- | ---: | --- | ---: | ---: | ---: |",
        ])
        for family in ("samples", "steps"):
            for result in runs:
                policy = result["policies"][family]
                feasible = {k: s for k, s in result["fixed"].items() if s["nfe"] <= policy["test_mean_nfe"]}
                key = max(feasible, key=lambda k: feasible[k]["val_ndcg20"])
                fixed = feasible[key]
                lines.append(
                    f"| {family} | {result['args']['seed']} | `{key}` | {fixed['nfe']} "
                    f"| {100*fixed['test']['ndcg20']:.4f} | {100*policy['adaptive']['ndcg20']:.4f} |"
                )
        lines.extend([
            "",
            "| 对比 | 低熵 ΔNDCG@20 (pp) | 中熵 ΔNDCG@20 (pp) | 高熵 ΔNDCG@20 (pp) | 高熵增量减低熵增量 (pp) |",
            "| --- | ---: | ---: | ---: | ---: |",
        ])
        for label, low, high in (
            ("候选数 1→5", "t10_m1_g1_e0", "t10_m5_g1_e0"),
            ("步数 5→15", "t5_m3_g1_e0", "t15_m3_g1_e0"),
        ):
            delta = {
                group: np.array([r["fixed"][high]["groups"][group]["ndcg20"]
                                 - r["fixed"][low]["groups"][group]["ndcg20"] for r in runs])
                for group in GROUPS
            }
            lines.append(f"| {label} | {pp(delta['low'])} | {pp(delta['mid'])} | {pp(delta['high'])}"
                         f" | {pp(delta['high']-delta['low'])} |")
        if "latency" in runs[0]:
            lines.extend([
                "",
                "| 微基准配置 | 1 条历史 (ms) | 128 条历史 (ms/批) |",
                "| --- | ---: | ---: |",
            ])
            settings = [key.split("/")[1] for key in runs[0]["latency"] if key.startswith("batch1/")]
            for key in settings:
                cells = [
                    avg([r["latency"][f"batch{batch}/{key}"]["median_ms_per_batch"] for r in runs])
                    for batch in (1, 128)
                ]
                lines.append(f"| `{key}` | {' | '.join(cells)} |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--runs", type=Path, default=Path("runs"))
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    runs = collect(args.runs)
    if not runs:
        cli.error(f"No completed runs under {args.runs}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(summary(runs), encoding="utf-8")
