import argparse
import torch
import numpy as np
import random   
import os
import shutil
import time
import importlib, importlib.util
from datetime import datetime, timedelta

from utils import Option, calculateMetrics, dumpTestResults, metricSummer


def load_getHyper(model, hyperparams_file=None):
    hyper_func = f"getHyper_{model}"
    if hyperparams_file:
        spec = importlib.util.spec_from_file_location("custom_hyperparams", hyperparams_file)
        if spec is None or spec.loader is None:
            raise ValueError(f"Cannot load hyperparams file: {hyperparams_file}")
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        return getattr(m, hyper_func)
    mod = importlib.import_module(f"Models.{model}.hyperparams")
    return getattr(mod, hyper_func)


def load_runModel(model):
    mod = importlib.import_module(f"Models.{model}.run")
    return getattr(mod, f"run_{model}")


def load_datasetDetails(dataset_details_file=None):
    if dataset_details_file:
        spec = importlib.util.spec_from_file_location("custom_datasetDetails", dataset_details_file)
        if spec is None or spec.loader is None:
            raise ValueError(f"Cannot load datasetDetails file: {dataset_details_file}")
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        return getattr(m, "datasetDetailsDict")
    from Dataset.datasetDetails import datasetDetailsDict
    return datasetDetailsDict


def format_time(seconds):
    return str(timedelta(seconds=int(seconds)))


def summarize_results(tag, n, metrics, seed=None, split_key="test"):
    if isinstance(metrics, dict):
        mean_d, std_d = metrics, {}
    else:
        all_seed_metrics = metrics
        if all_seed_metrics and isinstance(all_seed_metrics[0], dict):
            all_seed_metrics = [all_seed_metrics]
        mean_d, std_d = metricSummer(all_seed_metrics, split_key)
    s = f"[{tag}] n={n}" + (f" seed={seed}" if seed is not None else "")
    print(f"{s} MEAN {mean_d} | STD {std_d}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-d", "--dataset", type=str, default="HCP_REST", choices=["HCP_REST", "HCP_TASK", "PPMI"])
    parser.add_argument("-m", "--model", type=str, default="NeuroSSM", choices=["NeuroSSM"])
    parser.add_argument("-b", "--batchSize", type=int, default=32, help="Batch size for training")
    parser.add_argument("-a", "--analysis", action="store_true", help="Run gradient analysis (only for NeuroSSM model).")
    parser.add_argument("--device", type=int, default=0, help="CUDA device number to use.")
    parser.add_argument("--name", type=str, default="noname", help="Name for this run. If 'noname', a timestamped name will be used.")
    parser.add_argument("--skip_test", action="store_true", help="Skip final holdout test stage. Runs only subject-level CV validation on the training set.")
    parser.add_argument("--skip_cross_validation", action="store_true", help="Skip cross-validation stage. Only runs final holdout test stage.")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0,1,2,3,4], help="Random seeds to run.")
    parser.add_argument("--hyperparams-file", type=str, default=None, help="Path to a custom hyperparams.py file to use instead of the default for the model.")
    parser.add_argument("--dataset-details-file", type=str, default=None, help="Path to a custom datasetDetails.py file to use instead of the default.")
    parser.add_argument("--results-root", type=str, default="./Results", help="Root folder to store results.")
    argv = parser.parse_args()

    if argv.skip_test and not argv.skip_cross_validation:
        print("\n[INFO] --skip_test enabled: only CV validation will run.")
    if argv.skip_cross_validation and not argv.skip_test:
        print("\n[INFO] --skip_cross_validation enabled: only holdout test will run.")
    if argv.skip_test and argv.skip_cross_validation:
        print("\n[INFO] Both --skip_test and --skip_cross_validation enabled: no stage will run.")

    start = time.time()

    try:
        getHyper = load_getHyper(argv.model, argv.hyperparams_file)
        runModel = load_runModel(argv.model)
    except (ImportError, AttributeError) as e:
        raise ValueError(f"Model not found or naming mismatch for: {argv.model}") from e
    
    try:
        datasetDetailsDict = load_datasetDetails(argv.dataset_details_file)
    except (ImportError, AttributeError) as e:
        raise ValueError(f"Dataset details file not found or naming mismatch.") from e


    print("\nTest model is {}".format(argv.model))

    datasetName = argv.dataset
    datasetDetails = dict(datasetDetailsDict[datasetName]) 
    datasetDetails["batchSize"] = argv.batchSize
    hyperParams = getHyper()

    if hasattr(hyperParams, "dict"):
        print("Hyperparams :", hyperParams.dict)
    else:
        print("Hyperparams :", vars(hyperParams))

    print("Dataset details : {}".format(datasetDetails))

    resultRoot = argv.results_root
    datasetNameToResultFolder = {
        "HCP_REST" : f"{resultRoot}/HCP_REST",
        "HCP_TASK" : f"{resultRoot}/HCP_TASK",
        "PPMI"    : f"{resultRoot}/PPMI"
    }

    if(argv.name == "noname"):
        dumpPrepend = "{}_{}_{}".format(argv.name, argv.model, datetime.today().strftime('%Y-%m-%d-%H:%M:%S'))
        targetFolder = datasetNameToResultFolder[datasetName] + "/{}/{}".format(argv.model, dumpPrepend)
    else:
        dumpPrepend = argv.name
        targetFolder = datasetNameToResultFolder[datasetName] + "/{}/{}".format(argv.model, argv.name)

    print("Target folder : {}".format(targetFolder))
    os.makedirs(targetFolder, exist_ok=True)

    # copy hyperparams.py to target folder
    hyperparams_src = argv.hyperparams_file or f"Models/{argv.model}/hyperparams.py"
    hyperparams_dst = os.path.join(targetFolder, os.path.basename(hyperparams_src))
    if not os.path.exists(hyperparams_dst):
        shutil.copyfile(hyperparams_src, hyperparams_dst)

    # seeds
    seeds = argv.seeds
    torch.cuda.set_device(argv.device)

    # learning curve sizes
    trainSizes = datasetDetails.get("subjectSplitList", [-1])

    if argv.analysis:
        trainSizes = [100]  # only full train for analysis

    # print run plan
    print("\nRun plan:")
    print("  Dataset:", datasetName)
    print("  Model:", argv.model)
    print("  Seeds:", seeds)
    print("  Train sizes:", trainSizes)
    print("  Skip test:", argv.skip_test)
    print("  Device:", f"cuda:{argv.device}")

    # store metrics-by-n
    val_metrics_by_n = {}
    test_metrics_by_n = {}  # will remain empty if --skip_test

    for n in trainSizes:
        print(f"\n\n===== Learning curve n = {n}% of training subjects =====")
        n_start = time.time()

        # 1) CV validation stage
        if not argv.skip_cross_validation:
            results_val = []
            for seed in seeds:
                print(f"\n\n--- CV validation stage: seed {seed} ---\n")
                seed_start = time.time()
                torch.manual_seed(seed)
                torch.cuda.manual_seed_all(seed)
                np.random.seed(seed)
                random.seed(seed)

                detailsForRun = {**datasetDetails, "datasetSeed": seed, "trainSize": n}

                if(argv.model == "NeuroSSM"):
                    results = runModel(hyperParams, Option(detailsForRun), device="cuda:{}".format(argv.device), analysis=False)
                else:
                    results = runModel(hyperParams, Option(detailsForRun), device="cuda:{}".format(argv.device))

                metrics = calculateMetrics([results])
                seed_end = time.time()
                print(f"[VAL] Seed {seed} time: {format_time(seed_end - seed_start)}")
                summarize_results("VAL", f"{n}%", metrics, seed=seed)

                results_val.append(results)

            val_metrics_by_n[n] = calculateMetrics(results_val)
            print(f"\n\n[AVG VAL] n={n} computed over {len(seeds)} seeds")
            summarize_results("AVG VAL", n, val_metrics_by_n[n])

        # 2) Final holdout test stage
        if not argv.skip_test:
            results_test = []
            for seed in seeds:
                print(f"\n\n--- Holdout test stage: seed {seed} ---\n")
                seed_start = time.time()
                torch.manual_seed(seed)
                torch.cuda.manual_seed_all(seed)
                np.random.seed(seed)
                random.seed(seed)

                # foldCount == 1 triggers train = all holdout-train, test = all holdout-test
                detailsForTest = {**datasetDetails, "datasetSeed": seed, "trainSize": n, "foldCount": 1}

                if(argv.model == "NeuroSSM"):
                    results = runModel(hyperParams, Option(detailsForTest), device="cuda:{}".format(argv.device), analysis=argv.analysis)
                else:
                    results = runModel(hyperParams,Option(detailsForTest),device="cuda:{}".format(argv.device))

                results_test.append(results)
                metrics = calculateMetrics([results])
                seed_end = time.time()
                print(f"[TEST] Seed {seed} time: {format_time(seed_end - seed_start)}")
                summarize_results("TEST", f"{n}%", metrics, seed=seed)

            test_metrics_by_n[n] = calculateMetrics(results_test)
            print(f"\n\n[AVG TEST] n={n} computed over {len(seeds)} seeds")
            summarize_results("AVG TEST", n, test_metrics_by_n[n])

        n_end = time.time()
        print(f"Learning curve n={n} time: {format_time(n_end - n_start)}")

    # single consolidated dump
    dumpTestResults( hyperParams, val_metrics_by_n, test_metrics_by_n, targetFolder, dumpPrepend)

    end = time.time()
    elapsed_time = end - start

    print(f"Time taken: {format_time(elapsed_time)}")