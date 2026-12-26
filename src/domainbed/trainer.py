import collections
import copy
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.utils.data

from domainbed import algorithms
from domainbed import swad as swad_module
from domainbed.algorithms.gga_extended import ERM_GGA_Extended
from domainbed.datasets import get_dataset, split_dataset
from domainbed.evaluator import Evaluator
from domainbed.lib import misc, swa_utils
from domainbed.lib.fast_data_loader import FastDataLoader, InfiniteDataLoader
from domainbed.lib.query import Q

if torch.cuda.is_available():
    device = "cuda"
else:
    device = "cpu"


def json_handler(v):
    if isinstance(v, (Path, range)):
        return str(v)
    raise TypeError(f"`{type(v)}` is not JSON Serializable")


def train(
    test_envs, args, hparams, n_steps, checkpoint_freq, logger, writer, target_env=None
):
    # Normalize a single test environment index to a list.
    if not isinstance(test_envs, (list, tuple)):
        test_envs = [test_envs]

    logger.info("")

    #######################################################
    # setup dataset & loader
    #######################################################
    args.real_test_envs = test_envs  # for log
    algorithm_class = algorithms.get_algorithm_class(args.algorithm)
    if args.algorithm == "ERM_GGA" and hparams.get("gga_variant", "legacy") != "legacy":
        algorithm_class = ERM_GGA_Extended
    dataset, in_splits, out_splits = get_dataset(
        test_envs, args, hparams, algorithm_class
    )
    test_splits = []
    if hparams.indomain_test > 0.0:
        logger.info("!!! In-domain test mode On !!!")
        assert hparams["val_augment"] is False, (
            "indomain_test split the val set into val/test sets. "
            "Therefore, the val set should be not augmented."
        )
        val_splits = []
        for env_i, (out_split, _weights) in enumerate(out_splits):
            n = len(out_split) // 2
            seed = misc.seed_hash(args.trial_seed, env_i)
            val_split, test_split = split_dataset(out_split, n, seed=seed)
            val_splits.append((val_split, None))
            test_splits.append((test_split, None))
            logger.info(
                f"env {env_i}: out (#{len(out_split)}) -> "
                f"val (#{len(val_split)}) / test (#{len(test_split)})"
            )
        out_splits = val_splits

    if target_env is not None:
        testenv_name = f"te_{dataset.environments[target_env]}"
        logger.info(f"Target env = {target_env}")
    else:
        testenv_properties = [str(dataset.environments[i]) for i in test_envs]
        testenv_name = "te_" + "_".join(testenv_properties)

    logger.info(
        "Testenv name escaping {} -> {}".format(
            testenv_name, testenv_name.replace(".", "")
        )
    )
    testenv_name = testenv_name.replace(".", "")
    logger.info(f"Test envs = {test_envs}, name = {testenv_name}")

    hparams["test_env"] = testenv_name

    n_envs = len(dataset)
    train_envs = sorted(set(range(n_envs)) - set(test_envs))
    iterator = misc.SplitIterator(test_envs)
    batch_sizes = np.full([n_envs], hparams["batch_size"], dtype=int)

    batch_sizes[test_envs] = 0
    batch_sizes = batch_sizes.tolist()

    logger.info(
        f"Batch sizes for each domain: {batch_sizes} (total={sum(batch_sizes)})"
    )

    # calculate steps per epoch
    steps_per_epochs = [
        len(env) / batch_size
        for (env, _), batch_size in iterator.train(
            zip(in_splits, batch_sizes, strict=False)
        )
    ]
    steps_per_epoch = min(steps_per_epochs)
    # epoch is computed by steps_per_epoch
    prt_steps = ", ".join([f"{step:.2f}" for step in steps_per_epochs])
    logger.info(
        f"steps-per-epoch for each domain: {prt_steps} -> min = {steps_per_epoch:.2f}"
    )

    # setup loaders
    train_loaders = [
        InfiniteDataLoader(
            dataset=env,
            weights=env_weights,
            batch_size=batch_size,
            num_workers=dataset.N_WORKERS,
        )
        for (env, env_weights), batch_size in iterator.train(
            zip(in_splits, batch_sizes, strict=False)
        )
    ]

    # setup eval loaders
    eval_loaders_kwargs = []
    for _i, (env, _) in enumerate(in_splits + out_splits + test_splits):
        batchsize = hparams["test_batchsize"]
        loader_kwargs = {
            "dataset": env,
            "batch_size": batchsize,
            "num_workers": dataset.N_WORKERS,
        }
        if args.prebuild_loader:
            loader_kwargs = FastDataLoader(**loader_kwargs)
        eval_loaders_kwargs.append(loader_kwargs)

    eval_weights = [None for _, weights in (in_splits + out_splits + test_splits)]
    eval_loader_names = [f"env{i}_in" for i in range(len(in_splits))]
    eval_loader_names += [f"env{i}_out" for i in range(len(out_splits))]
    eval_loader_names += [f"env{i}_inTE" for i in range(len(test_splits))]
    eval_meta = list(
        zip(eval_loader_names, eval_loaders_kwargs, eval_weights, strict=False)
    )

    #######################################################
    # setup algorithm (model)
    #######################################################
    algorithm = algorithm_class(
        dataset.input_shape,
        dataset.num_classes,
        len(dataset) - len(test_envs),
        hparams,
    )

    algorithm.to(device)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    n_params = sum([p.numel() for p in algorithm.parameters()])
    logger.info(f"# of params = {n_params}")

    train_minibatches_iterator = zip(*train_loaders, strict=False)
    checkpoint_vals = collections.defaultdict(list)

    #######################################################
    # start training loop
    #######################################################
    evaluator = Evaluator(
        test_envs,
        eval_meta,
        n_envs,
        logger,
        evalmode=args.evalmode,
        debug=args.debug,
        target_env=target_env,
    )

    swad = None
    if hparams["swad"]:
        swad_algorithm = swa_utils.AveragedModel(algorithm)
        swad_cls = getattr(swad_module, hparams["swad"])
        swad = swad_cls(evaluator, **hparams.swad_kwargs)

    last_results_keys = None
    records = []
    epochs_path = args.out_dir / "results.jsonl"

    for step in range(n_steps):
        step_start_time = time.time()
        # batches_dictlist: [{env0_data_key: tensor, env0_...}, env1_..., ...]
        batches_dictlist = next(train_minibatches_iterator)
        # batches: {data_key: [env0_tensor, ...], ...}
        batches = misc.merge_dictlist(batches_dictlist)
        # print(len(batches))
        # print(len(batches.items()))

        # to device
        batches = {
            key: [tensor.to(device) for tensor in tensorlist]
            for key, tensorlist in batches.items()
        }

        inputs = {**batches, "step": step}

        grad_diag_vals = {}
        grad_diag_time = 0.0

        if (
            args.algorithm == "ERM"
            and args.grad_diag_start <= step <= args.grad_diag_end
            and args.grad_diag_freq > 0
            and step % args.grad_diag_freq == 0
        ):
            _grad_diag_start_time = time.time()

            grad_diag_vals = algorithm.gradient_similarity_diagnostic(
                batches["x"], batches["y"]
            )

            grad_diag_time = time.time() - _grad_diag_start_time

        if args.algorithm in ["ERM_GGA"] and (
            hparams["start_step"] <= step <= hparams["end_step"]
            or (
                hparams["extra_search"] == "y"
                and hparams["extra_search_start"] <= step <= hparams["extra_search_end"]
            )
        ):
            search_start = time.time()
            step_vals = algorithm.update_simulated_annealing(**inputs)
            step_vals["gga_search_time_sec"] = time.time() - search_start
            candidate_count = int(step_vals.get("gga_candidate_count", hparams["na"]))
            step_vals["gga_candidate_count"] = candidate_count
            step_vals["gga_accepted_count"] = int(
                step_vals.get(
                    "gga_accepted_count",
                    round(float(step_vals["gga_accept_rate"]) * candidate_count),
                )
            )
            diag_record = {
                "step": int(step),
                "testenv_name": str(testenv_name),
                "seed": int(args.seed),
                "fold_seed": int(getattr(args, "fold_seed", args.seed)),
                **{k: v for k, v in step_vals.items() if k.startswith("gga_")},
            }
            with open(args.out_dir / "gga_gradient_diagnostics.jsonl", "a") as f:
                f.write(json.dumps(diag_record, sort_keys=True) + "\n")

        elif args.algorithm in ["GGA_L"]:
            step_vals = algorithm.update_perturbed(**inputs)

        else:
            step_vals = algorithm.update(**inputs)
        if grad_diag_vals:
            writer.add_scalars_with_prefix(
                grad_diag_vals, step, f"{testenv_name}/gradient_diagnostics/"
            )

            diagnostic_path = args.out_dir / "gradient_diagnostics.jsonl"

            diagnostic_record = {
                "step": int(step),
                "testenv_name": str(testenv_name),
                "diagnostic_time_sec": float(grad_diag_time),
                **grad_diag_vals,
            }

            with open(diagnostic_path, "a") as diagnostic_file:
                diagnostic_file.write(
                    json.dumps(diagnostic_record, sort_keys=True, default=json_handler)
                    + "\n"
                )

        for key, val in step_vals.items():
            checkpoint_vals[key].append(val)
        checkpoint_vals["step_time"].append(time.time() - step_start_time)

        if swad:
            # swad_algorithm is segment_swa for swad
            swad_algorithm.update_parameters(algorithm, step=step)

        if step % checkpoint_freq == 0:
            results = {
                "step": step,
                "epoch": step / steps_per_epoch,
                "num_params": n_params,
            }
            if torch.cuda.is_available():
                results["peak_cuda_allocated_mb"] = (
                    torch.cuda.max_memory_allocated() / (1024**2)
                )
                results["peak_cuda_reserved_mb"] = torch.cuda.max_memory_reserved() / (
                    1024**2
                )

            for key, val in checkpoint_vals.items():
                results[key] = np.mean(val)

            eval_start_time = time.time()
            accuracies, summaries = evaluator.evaluate(algorithm)
            results["eval_time"] = time.time() - eval_start_time

            # results = (epochs, loss, step, step_time)
            results_keys = (
                list(summaries.keys())
                + sorted(accuracies.keys())
                + list(results.keys())
            )
            # merge results
            results.update(summaries)
            results.update(accuracies)

            # print
            if results_keys != last_results_keys:
                logger.info(misc.to_row(results_keys))
                last_results_keys = results_keys
            logger.info(misc.to_row([results[key] for key in results_keys]))
            records.append(copy.deepcopy(results))

            # update results to record
            results.update({"hparams": dict(hparams), "args": vars(args)})

            with open(epochs_path, "a") as f:
                f.write(
                    json.dumps(results, sort_keys=True, default=json_handler) + "\n"
                )

            checkpoint_vals = collections.defaultdict(list)

            writer.add_scalars_with_prefix(summaries, step, f"{testenv_name}/summary/")
            writer.add_scalars_with_prefix(accuracies, step, f"{testenv_name}/all/")

            if args.model_save and step >= args.model_save:
                ckpt_dir = args.out_dir / "checkpoints"
                ckpt_dir.mkdir(exist_ok=True)

                test_env_str = ",".join(map(str, test_envs))
                filename = f"TE{test_env_str}_{step}.pth"
                if len(test_envs) > 1 and target_env is not None:
                    train_env_str = ",".join(map(str, train_envs))
                    filename = f"TE{target_env}_TR{train_env_str}_{step}.pth"
                path = ckpt_dir / filename

                save_dict = {
                    "args": vars(args),
                    "model_hparams": dict(hparams),
                    "test_envs": test_envs,
                    "model_dict": algorithm.cpu().state_dict(),
                }
                algorithm.cuda()
                if not args.debug:
                    torch.save(save_dict, path)
                else:
                    logger.debug(f"DEBUG Mode -> no save (org path: {path})")

            # swad
            if swad:

                def prt_results_fn(results, avgmodel, results_keys=results_keys):
                    step_str = f" [{avgmodel.start_step}-{avgmodel.end_step}]"
                    row = misc.to_row(
                        [results[key] for key in results_keys if key in results]
                    )
                    logger.info(row + step_str)

                swad.update_and_evaluate(
                    swad_algorithm,
                    results["train_out"],
                    results["tr_outloss"],
                    prt_results_fn,
                )

                if hasattr(swad, "dead_valley") and swad.dead_valley:
                    logger.info("SWAD valley is dead -> early stop !")
                    break

                swad_algorithm = swa_utils.AveragedModel(algorithm)  # reset

        if step % int(args.tb_freq) == 0:
            # add step values only for tb log
            writer.add_scalars_with_prefix(step_vals, step, f"{testenv_name}/summary/")

    # find best
    logger.info("---")
    records = Q(records)
    oracle_best = records.argmax("test_out")["test_in"]
    iid_best = records.argmax("train_out")["test_in"]
    last = records[-1]["test_in"]

    if hparams.indomain_test:
        # if test set exist, use test set for indomain results
        in_key = "train_inTE"
    else:
        in_key = "train_out"

    iid_best_indomain = records.argmax("train_out")[in_key]
    last_indomain = records[-1][in_key]

    ret = {
        "oracle": oracle_best,
        "iid": iid_best,
        "last": last,
        "last (inD)": last_indomain,
        "iid (inD)": iid_best_indomain,
    }

    if "test_target_all" in records[-1]:
        ret["iid (target all)"] = records.argmax("train_out")["test_target_all"]
        ret["last (target all)"] = records[-1]["test_target_all"]

    # Evaluate SWAD
    if swad:
        swad_algorithm = swad.get_final_model()
        if hparams["freeze_bn"] is False:
            n_steps = 500 if not args.debug else 10
            logger.warning(f"Update SWAD BN statistics for {n_steps} steps ...")
            swa_utils.update_bn(train_minibatches_iterator, swad_algorithm, n_steps)

        logger.warning("Evaluate SWAD ...")
        accuracies, summaries = evaluator.evaluate(swad_algorithm)
        results = {**summaries, **accuracies}
        start = swad_algorithm.start_step
        end = swad_algorithm.end_step
        step_str = f" [{start}-{end}]  (N={swad_algorithm.n_averaged})"
        row = (
            misc.to_row([results[key] for key in results_keys if key in results])
            + step_str
        )
        logger.info(row)

        ret["SWAD"] = results["test_in"]
        ret["SWAD (inD)"] = results[in_key]

    for k, acc in ret.items():
        logger.info(f"{k} = {acc:.3%}")

    # remove custom model weights before returning
    # Specify the path of the file to be deleted
    file_paths = [
        hparams["logdir"] / "network_start.pt",
        hparams["logdir"] / "network_best.pt",
    ]
    # Check if the file exists before attempting to delete it
    for file in file_paths:
        if os.path.exists(file):
            os.remove(file)
            print(f"The file {file} has been deleted.")

    return ret, records
