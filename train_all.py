import argparse
import collections
import random
import sys
from pathlib import Path

import numpy as np
import PIL
import torch
import torchvision
from prettytable import PrettyTable
from sconf import Config

from domainbed import hparams_registry
from domainbed.datasets import get_dataset
from domainbed.lib import misc
from domainbed.lib.logger import Logger
from domainbed.lib.writers import get_writer
from domainbed.trainer import train


def main() -> None:
    """Run the configured domain-generalization experiment."""
    parser = argparse.ArgumentParser(description="Domain generalization")
    parser.add_argument("name", type=str)
    parser.add_argument("configs", nargs="*")
    parser.add_argument("--data_dir", type=str, default="datadir/")
    parser.add_argument("--dataset", type=str, default="PACS")
    parser.add_argument("--algorithm", type=str, default="ERM")
    parser.add_argument(
        "--trial_seed",
        type=int,
        default=0,
        help="Trial number (used for seeding split_dataset and random_hparams).",
    )
    parser.add_argument("--seed", type=int, default=0, help="Seed for everything else")
    parser.add_argument(
        "--steps",
        type=int,
        default=None,
        help="Number of steps. Default is dataset-dependent.",
    )
    parser.add_argument(
        "--checkpoint_freq",
        type=int,
        default=None,
        help="Checkpoint every N steps. Default is dataset-dependent.",
    )
    parser.add_argument(
        "--test_envs", type=int, nargs="+", default=None
    )  # sketch in PACS
    parser.add_argument("--holdout_fraction", type=float, default=0.2)
    parser.add_argument(
        "--model_save", default=None, type=int, help="Model save start step"
    )
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--tb_freq", default=10)
    parser.add_argument("--grad_diag_start", type=int, default=100)

    parser.add_argument("--grad_diag_end", type=int, default=200)

    parser.add_argument("--grad_diag_freq", type=int, default=10)

    parser.add_argument("--debug", action="store_true", help="Run w/ debug mode")
    parser.add_argument(
        "--show", action="store_true", help="Show args and hparams w/o run"
    )
    parser.add_argument(
        "--evalmode",
        default="fast",
        help="[fast, all]. if fast, ignore train_in datasets in evaluation time.",
    )
    parser.add_argument(
        "--prebuild_loader", action="store_true", help="Pre-build eval loaders"
    )
    parser.add_argument(
        "--grad_fn", default="sum", help="Gradient Aggregation Function for SAM-DG"
    )
    parser.add_argument("--train_output", default="train_output", help="train-output")
    parser.add_argument(
        "--neighborhoodSize",
        type=float,
        default=0.000001,
        help="neighborhoodSize for noise in params",
    )
    parser.add_argument(
        "--start_step", type=int, default=100, help="start step of the annealing"
    )
    parser.add_argument(
        "--end_step", type=int, default=150, help="end step of the annealing"
    )
    parser.add_argument(
        "--na",
        type=int,
        default=250,
        help="number of GGA candidate perturbations per search call",
    )
    parser.add_argument(
        "--extra_search", default="n", help="search for extra steps further down"
    )
    parser.add_argument("--batch_size", type=int, default="32", help="batch_size_test")
    parser.add_argument(
        "--extra_search_start", type=int, default=None, help="end step of the annealing"
    )
    parser.add_argument(
        "--extra_search_end", type=int, default=None, help="end step of the annealing"
    )
    parser.add_argument(
        "--gga_l_gamma", type=float, default=0.001, help="gamma hp for GGA_L"
    )

    parser.add_argument(
        "--gga_variant", choices=["legacy", "completion", "v4"], default="legacy"
    )
    parser.add_argument(
        "--fold_seed_protocol",
        choices=["auto", "sequential", "reset"],
        default="auto",
    )
    parser.add_argument(
        "--gga_similarity_target", choices=["min", "mean"], default="min"
    )
    parser.add_argument(
        "--gga_perturbation_mode", choices=["global", "layerwise"], default="global"
    )
    parser.add_argument(
        "--gga_layer_scale_policy",
        choices=["historical", "bounded"],
        default="historical",
        help="Preserve historical scaling or enforce bounds after normalization.",
    )
    parser.add_argument("--gga_layer_scale_min", type=float, default=0.5)
    parser.add_argument("--gga_layer_scale_max", type=float, default=2.0)
    parser.add_argument("--gga_ema_beta", type=float, default=0.9)
    parser.add_argument("--gga_budget_min", type=int, default=None)
    parser.add_argument("--gga_budget_max", type=int, default=None)
    parser.add_argument("--gga_budget_gain_target", type=float, default=0.15)
    parser.add_argument("--gga_budget_accept_target", type=float, default=0.05)

    args, left_argv = parser.parse_known_args()
    if args.fold_seed_protocol == "auto":
        args.fold_seed_protocol = (
            "reset" if args.gga_variant != "legacy" else "sequential"
        )
    if args.gga_budget_max is None:
        args.gga_budget_max = args.na
    if args.gga_budget_min is None:
        args.gga_budget_min = min(128, args.gga_budget_max)
    if args.gga_variant == "completion":
        args.gga_budget_min = args.na
        args.gga_budget_max = args.na
    if args.gga_variant != "legacy" and args.algorithm != "ERM_GGA":
        parser.error("Use --algorithm ERM_GGA with an extended GGA variant.")
    if args.gga_variant == "legacy" and (
        args.gga_similarity_target != "min" or args.gga_perturbation_mode != "global"
    ):
        parser.error("Use --gga_variant completion or v4 for extended search.")

    # setup hparams
    hparams = hparams_registry.default_hparams(args.algorithm, args.dataset)

    keys = ["config.yaml"] + args.configs
    keys = [open(key, encoding="utf8") for key in keys]
    hparams = Config(*keys, default=hparams)
    hparams.argv_update(left_argv)
    hparams["grad_fn"] = args.grad_fn
    hparams["extra_search"] = args.extra_search
    hparams["batch_size"] = args.batch_size

    # setup debug
    if args.debug:
        args.checkpoint_freq = 5
        args.steps = 10
        args.name += "_debug"

    timestamp = misc.timestamp()
    args.unique_name = f"{timestamp}_{args.name}"

    # path setup
    args.work_dir = Path(".")
    args.data_dir = Path(args.data_dir)

    args.out_root = args.work_dir / Path(args.train_output) / args.dataset
    args.out_dir = args.out_root / args.unique_name
    args.out_dir.mkdir(exist_ok=True, parents=True)

    writer = get_writer(args.out_root / "runs" / args.unique_name)
    logger = Logger.get(args.out_dir / "log.txt")

    # My hparams
    hparams["logdir"] = args.out_dir
    hparams["neighborhoodSize"] = float(args.neighborhoodSize)
    hparams["start_step"] = args.start_step
    hparams["end_step"] = args.end_step
    hparams["na"] = args.na
    for key in (
        "gga_variant",
        "gga_similarity_target",
        "gga_perturbation_mode",
        "gga_layer_scale_policy",
        "gga_layer_scale_min",
        "gga_layer_scale_max",
        "gga_ema_beta",
        "gga_budget_min",
        "gga_budget_max",
        "gga_budget_gain_target",
        "gga_budget_accept_target",
    ):
        hparams[key] = getattr(args, key)
    hparams["extra_search_start"] = args.extra_search_start
    hparams["extra_search_end"] = args.extra_search_end
    hparams["gga_l_gamma"] = args.gga_l_gamma

    if args.debug:
        logger.setLevel("DEBUG")
    cmd = " ".join(sys.argv)
    logger.info(f"Command :: {cmd}")

    logger.nofmt("Environment:")
    logger.nofmt("\tPython: {}".format(sys.version.split(" ")[0]))
    logger.nofmt(f"\tPyTorch: {torch.__version__}")
    logger.nofmt(f"\tTorchvision: {torchvision.__version__}")
    logger.nofmt(f"\tCUDA: {torch.version.cuda}")
    logger.nofmt(f"\tCUDNN: {torch.backends.cudnn.version()}")
    logger.nofmt(f"\tNumPy: {np.__version__}")
    logger.nofmt(f"\tPIL: {PIL.__version__}")

    # Different to DomainBed, we support CUDA only.
    assert torch.cuda.is_available(), "CUDA is not available"

    logger.nofmt("Args:")
    for k, v in sorted(vars(args).items()):
        logger.nofmt(f"\t{k}: {v}")

    logger.nofmt("HParams:")
    for line in hparams.dumps().split("\n"):
        logger.nofmt("\t" + line)

    if args.show:
        sys.exit()

    # seed
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.deterministic = args.deterministic
    torch.backends.cudnn.benchmark = not args.deterministic

    # Dummy datasets for logging information.
    # Real dataset will be re-assigned in train function.
    # test_envs only decide transforms; simply set to zero.
    dataset, _in_splits, _out_splits = get_dataset([0], args, hparams)

    # print dataset information
    logger.nofmt("Dataset:")
    logger.nofmt(
        f"\t[{args.dataset}] #envs={len(dataset)}, #classes={dataset.num_classes}"
    )
    for i, env_property in enumerate(dataset.environments):
        logger.nofmt(f"\tenv{i}: {env_property} (#{len(dataset[i])})")
    logger.nofmt("")

    n_steps = args.steps or dataset.N_STEPS
    checkpoint_freq = args.checkpoint_freq or dataset.CHECKPOINT_FREQ
    logger.info(f"n_steps = {n_steps}")
    logger.info(f"checkpoint_freq = {checkpoint_freq}")

    org_n_steps = n_steps
    n_steps = (n_steps // checkpoint_freq) * checkpoint_freq + 1
    logger.info(f"n_steps is updated to {org_n_steps} => {n_steps} for checkpointing")

    if not args.test_envs:
        args.test_envs = [[te] for te in range(len(dataset))]
    logger.info(f"Target test envs = {args.test_envs}")

    ###########################################################################
    # Run
    ###########################################################################
    all_records = []
    results = collections.defaultdict(list)

    for test_env in args.test_envs:
        if args.fold_seed_protocol == "reset":
            env_ids = test_env if isinstance(test_env, (list, tuple)) else [test_env]
            fold_seed = misc.seed_hash(
                args.seed, "target_fold", tuple(int(i) for i in env_ids)
            )
            random.seed(fold_seed)
            np.random.seed(fold_seed)
            torch.manual_seed(fold_seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(fold_seed)
            args.fold_seed = fold_seed
            logger.info(f"Fold RNG reset: {env_ids}, fold_seed={fold_seed}")
        res, records = train(
            test_env,
            args=args,
            hparams=hparams,
            n_steps=n_steps,
            checkpoint_freq=checkpoint_freq,
            logger=logger,
            writer=writer,
        )
        all_records.append(records)
        for k, v in res.items():
            results[k].append(v)

    # log summary table
    logger.info("=== Summary ===")
    logger.info(f"Command: {' '.join(sys.argv)}")
    logger.info(f"Unique name: {args.unique_name}")
    logger.info(f"Out path: {args.out_dir}")
    logger.info(f"Algorithm: {args.algorithm}")
    logger.info(f"Dataset: {args.dataset}")

    selected_env_labels = []

    for test_env in args.test_envs:
        env_ids = test_env if isinstance(test_env, (list, tuple)) else [test_env]

        label = "+".join(dataset.environments[int(i)] for i in env_ids)
        selected_env_labels.append(label)

    table = PrettyTable(["Selection"] + selected_env_labels + ["Avg."])
    for key, row in results.items():
        row.append(np.mean(row))
        row = [f"{acc:.3%}" for acc in row]
        table.add_row([key] + row)
    logger.nofmt(table)


if __name__ == "__main__":
    main()
