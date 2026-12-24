import csv
import gc
import random
from pathlib import Path
from itertools import combinations
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from domainbed import algorithms
from domainbed.datasets import get_dataset


ROOT = Path("/data/GGA/results/PACS")
OUT = ROOT / "gradient_similarity_analysis"
OUT.mkdir(parents=True, exist_ok=True)

RUNS = {
    "ERM": {
        0: "261116_16-16-52_PACS_ERM_v7_seed0",
        1: "261116_18-14-43_PACS_ERM_v7_seed1",
        2: "261116_20-12-57_PACS_ERM_v7_seed2",
    },
    "GGA": {
        0: "261117_09-53-38_PACS_GGA_v7_seed0",
        1: "261117_23-03-23_PACS_GGA_v7_seed1",
        2: "261118_12-13-39_PACS_GGA_v7_seed2",
    }
}

BATCH_SIZE = 48
N_BATCHES = 5
ENV_NAMES = ["art_painting", "cartoon", "photo", "sketch"]

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False


def save_csv(path, rows):
    if not rows:
        raise RuntimeError(f"没有数据可保存: {path}")

    # 自动合并所有测试域产生的字段
    fieldnames = list(dict.fromkeys(
        key for row in rows for key in row.keys()
    ))

    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=fieldnames
        )
        writer.writeheader()
        writer.writerows(rows)


def analyze_checkpoint(algorithm_name, seed, test_env):

    run_name = RUNS[algorithm_name][seed]

    checkpoint_path = (
        ROOT / run_name /
        "checkpoints" / f"TE{test_env}_5000.pth"
    )

    if not checkpoint_path.exists():
        raise FileNotFoundError(checkpoint_path)

    print("\n" + "=" * 65)
    print(f"{algorithm_name} | Seed {seed} | TE{test_env}")
    print("=" * 65)

    ckpt = torch.load(
        checkpoint_path, map_location="cpu"
    )

    args_dict = ckpt["args"]
    hparams = dict(ckpt["model_hparams"])
    test_envs = ckpt["test_envs"]

    assert test_envs == [test_env], (
        f"测试域不匹配: {test_envs}"
    )

    assert int(hparams["batch_size"]) == BATCH_SIZE

    args = SimpleNamespace(
        dataset=args_dict["dataset"],
        data_dir=args_dict["data_dir"],
        holdout_fraction=args_dict["holdout_fraction"],
        trial_seed=args_dict["trial_seed"],
    )

    algorithm_class = algorithms.get_algorithm_class(
        args_dict["algorithm"]
    )

    dataset, in_splits, out_splits = get_dataset(
        test_envs, args, hparams, algorithm_class
    )

    model = algorithm_class(
        dataset.input_shape,
        dataset.num_classes,
        len(dataset) - len(test_envs),
        hparams,
    )

    model.load_state_dict(
        ckpt["model_dict"], strict=True
    )

    model.to(DEVICE)
    model.train()

    params = tuple(
        p for p in model.network.parameters()
        if p.requires_grad
    )

    train_envs = [
        i for i in range(len(dataset))
        if i not in test_envs
    ]

    print("训练域:", [
        dataset.environments[i] for i in train_envs
    ])

    # 为每个训练域预先确定相同的随机样本索引。
    # ERM 和 GGA 使用相同 seed / TE 时，抽取完全相同的样本。
    selected_indices = {}

    for env_i in train_envs:

        split = in_splits[env_i][0]

        rng = np.random.RandomState(
            42000 + seed * 1000 + test_env * 100 + env_i
        )

        required = N_BATCHES * BATCH_SIZE

        if len(split) < required:
            raise RuntimeError(
                f"训练域 {env_i} 数据不足: {len(split)}"
            )

        selected_indices[env_i] = rng.choice(
            len(split),
            size=required,
            replace=False
        ).reshape(N_BATCHES, BATCH_SIZE)

    rows = []

    pair_labels = [
        (
            f"sim_{dataset.environments[i]}"
            f"__{dataset.environments[j]}"
        )
        for i, j in combinations(train_envs, 2)
    ]

    for batch_no in range(N_BATCHES):

        xs = []
        ys = []

        # 读取每个训练域48张图片
        for env_i in train_envs:

            split = in_splits[env_i][0]

            indices = selected_indices[env_i][batch_no]

            # 固定增强随机性，使 ERM/GGA 配对使用相同输入
            augment_seed = (
                52000 + seed * 100000
                + test_env * 1000
                + batch_no * 10 + env_i
            )

            set_seed(augment_seed)

            loader = DataLoader(
                Subset(split, indices.tolist()),
                batch_size=BATCH_SIZE,
                shuffle=False,
                num_workers=0
            )

            batch = next(iter(loader))

            xs.append(batch["x"].to(DEVICE))
            ys.append(batch["y"].to(DEVICE))

        # 逐域计算梯度
        grads = []

        for env_i, x, y in zip(train_envs, xs, ys):

            # 固定 Dropout 等随机操作
            gradient_seed = (
                90000 + seed * 100000
                + test_env * 1000
                + batch_no * 10 + env_i
            )

            set_seed(gradient_seed)

            logits = model.predict(x)
            loss = F.cross_entropy(logits, y)

            grad_tuple = torch.autograd.grad(
                loss,
                params,
                retain_graph=False,
                allow_unused=True
            )

            flat_grad = torch.cat([
                (
                    torch.zeros_like(p)
                    if g is None else g
                ).detach().reshape(-1)
                for p, g in zip(params, grad_tuple)
            ])

            grads.append(flat_grad)

        # 三组两两余弦相似度
        similarities = {}

        for label, (i, j) in zip(
            pair_labels,
            combinations(range(len(grads)), 2)
        ):

            sim = F.cosine_similarity(
                grads[i], grads[j], dim=0
            ).item()

            similarities[label] = sim

        min_sim = min(similarities.values())

        row = {
            "Algorithm": algorithm_name,
            "Seed": seed,
            "TestEnv": ENV_NAMES[test_env],
            "Batch": batch_no + 1,
            "BatchSize": BATCH_SIZE,
            "TrainDomains": ",".join(
                str(dataset.environments[i])
                for i in train_envs
            ),
        }

        row.update(similarities)
        row["min_similarity"] = min_sim

        rows.append(row)

        print(
            f"Batch {batch_no + 1}/{N_BATCHES}: "
            f"min_similarity = {min_sim:.6f}"
        )

    print("完成:", algorithm_name, seed, ENV_NAMES[test_env])

    return rows


# =====================================================
# 批量处理24个模型
# =====================================================

all_rows = []

for algorithm_name in ["ERM", "GGA"]:

    for seed in [0, 1, 2]:

        for test_env in range(4):

            rows = analyze_checkpoint(
                algorithm_name, seed, test_env
            )

            all_rows.extend(rows)

            # 每完成一个模型就保存一次，防止中断丢失进度
            save_csv(
                OUT / "gradient_similarity_per_batch.csv",
                all_rows
            )

            gc.collect()

            if torch.cuda.is_available():
                torch.cuda.empty_cache()


# =====================================================
# 第一层统计：每个模型5个批次的均值和标准差
# =====================================================

run_summary = []

group_keys = sorted(set(
    (r["Algorithm"], r["Seed"], r["TestEnv"])
    for r in all_rows
))

# 固定记录四个域之间的全部六种可能组合
pair_columns = [
    f"sim_{ENV_NAMES[i]}__{ENV_NAMES[j]}"
    for i, j in combinations(range(4), 2)
]

metrics = pair_columns + ["min_similarity"]

for alg, seed, te in group_keys:

    group = [
        r for r in all_rows
        if r["Algorithm"] == alg
        and r["Seed"] == seed
        and r["TestEnv"] == te
    ]

    result = {
        "Algorithm": alg,
        "Seed": seed,
        "TestEnv": te,
        "N_Batches": len(group),
        "BatchSize": BATCH_SIZE,
    }

    for metric in metrics:

        # 不同测试域对应不同的三组训练域组合
        values = np.array([
            float(r[metric])
            for r in group if metric in r
        ], dtype=float)

        if values.size:
            result[f"{metric}_mean"] = values.mean()
            result[f"{metric}_std"] = values.std(ddof=1)

    run_summary.append(result)


save_csv(
    OUT / "gradient_similarity_per_run.csv",
    run_summary
)


# =====================================================
# 第二层统计：三个种子的均值和标准差
# =====================================================

seed_summary = []

for alg in ["ERM", "GGA"]:

    for te in ENV_NAMES:

        group = [
            r for r in run_summary
            if r["Algorithm"] == alg
            and r["TestEnv"] == te
        ]

        for metric in metrics:

            values = np.array([
                float(r[f"{metric}_mean"])
                for r in group
                if f"{metric}_mean" in r
            ], dtype=float)

            if values.size:
                seed_summary.append({
                    "Algorithm": alg,
                    "TestEnv": te,
                    "Metric": metric,
                    "MeanAcrossSeeds": values.mean(),
                    "StdAcrossSeeds": values.std(ddof=1),
                    "NSeeds": len(values),
                })


save_csv(
    OUT / "gradient_similarity_mean_std.csv",
    seed_summary
)


print("\n" + "=" * 65)
print("全部梯度相似度分析完成")
print("=" * 65)

print("模型数量:", len(run_summary))
print("批次记录:", len(all_rows))
print("统计指标:", len(metrics))

for path in [
    OUT / "gradient_similarity_per_batch.csv",
    OUT / "gradient_similarity_per_run.csv",
    OUT / "gradient_similarity_mean_std.csv",
]:
    print("结果文件:", path)

print("\nGPU分析结束。")
