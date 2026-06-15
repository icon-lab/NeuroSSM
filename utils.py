from sklearn import metrics as skmetr
import numpy as np
import copy
import os
import torch


class Option(object):
    def __init__(self, my_dict):
        self.dict = my_dict
        for key in my_dict:
            setattr(self, key, my_dict[key])

    def copy(self):
        return Option(copy.deepcopy(self.dict))


def metricSummer(all_seed_metrics, split_name):
    meanMetrics_seeds = []
    stdMetrics_seeds = []

    for seed_metrics in all_seed_metrics:
        # If seed_metrics is actually a single fold dict, wrap it
        if isinstance(seed_metrics, dict):
            seed_metrics = [seed_metrics]

        vals_by_key = {}
        for fold_metric in seed_metrics:
            if not isinstance(fold_metric, dict) or split_name not in fold_metric:
                continue
            d = fold_metric[split_name]
            for k, v in d.items():
                vals_by_key.setdefault(k, []).append(v)

        if not vals_by_key:
            continue

        meanMetric = {k: float(np.mean(vs)) for k, vs in vals_by_key.items()}
        stdMetric  = {k: float(np.std(vs))  for k, vs in vals_by_key.items()}

        meanMetrics_seeds.append(meanMetric)
        stdMetrics_seeds.append(stdMetric)

    if len(meanMetrics_seeds) == 0:
        return {}, {}

    keys = list(meanMetrics_seeds[0].keys())
    meanMetric_all = {}
    stdMetric_all  = {}

    for k in keys:
        seed_vals = [m[k] for m in meanMetrics_seeds]
        meanMetric_all[k] = float(np.mean(seed_vals))
        stdMetric_all[k]  = float(np.std(seed_vals))

    return meanMetric_all, stdMetric_all


def calculateMetric(result, n_classes):
    labels = result["labels"]
    predictions = result["predictions"]

    isMultiClass = np.max(labels) > 1
    hasProbs = "probs" in result

    probs = result["probs"] if hasProbs else None

    accuracy = skmetr.accuracy_score(labels, predictions)

    if isMultiClass:
        # F1 instead of precision/recall
        f1 = skmetr.f1_score(labels, predictions, average="micro")
        if hasProbs:
            present = np.unique(labels)
            if len(present) == n_classes:
                roc = skmetr.roc_auc_score(labels, probs, average="macro", multi_class="ovr")
            else:
                roc = np.nan
        else:
            roc = np.nan
    else:
        # Binary
        f1 = skmetr.f1_score(labels, predictions, average="binary")
        if hasProbs:
            roc = skmetr.roc_auc_score(labels, probs[:, 1])
        else:
            roc = np.nan

    return {"accuracy": accuracy, "f1": f1, "roc": roc}


def calculateMetrics(results_by_seed):

    all_seed_metrics = []

    for results in results_by_seed:  # per-seed
        fold_metrics = []

        for result in results:  # per-fold
            train_results = result["train"]
            test_results  = result["test"]

            train_labels = train_results["labels"]
            train_predictions = train_results["predictions"]
            train_probs = train_results.get("probs", None)

            test_labels = test_results["labels"]
            test_predictions = test_results["predictions"]
            test_probs = test_results.get("probs", None)

            isMultiClass = np.max(test_labels) > 1
            hasTrainProbs = train_probs is not None
            hasTestProbs  = test_probs is not None

            # metrics
            train_accuracy = skmetr.accuracy_score(train_labels, train_predictions)
            test_accuracy  = skmetr.accuracy_score(test_labels,  test_predictions)

            if isMultiClass:
                train_f1 = skmetr.f1_score(train_labels, train_predictions, average="macro")
                test_f1  = skmetr.f1_score(test_labels,  test_predictions,  average="macro")

                if hasTrainProbs:
                    train_roc = skmetr.roc_auc_score(train_labels, train_probs, average="macro", multi_class="ovr")
                else:
                    train_roc = np.nan

                if hasTestProbs:
                    test_roc = skmetr.roc_auc_score(test_labels, test_probs, average="macro", multi_class="ovr")
                else:
                    test_roc = np.nan
            else:
                train_f1 = skmetr.f1_score(train_labels, train_predictions, average="binary")
                test_f1  = skmetr.f1_score(test_labels,  test_predictions,  average="binary")

                if hasTrainProbs:
                    train_roc = skmetr.roc_auc_score(train_labels, train_probs[:, 1])
                else:
                    train_roc = np.nan

                if hasTestProbs:
                    test_roc = skmetr.roc_auc_score(test_labels, test_probs[:, 1])
                else:
                    test_roc = np.nan

            fold_metrics.append({
                "train": {"accuracy": train_accuracy, "f1": train_f1, "roc": train_roc},
                "test":  {"accuracy": test_accuracy,  "f1": test_f1,  "roc": test_roc}
            })

        all_seed_metrics.append(fold_metrics)

    return all_seed_metrics


def dumpTestResults(hyperParams, val_metrics_by_n, test_metrics_by_n, targetFolder, dumpPrepend):
    # helpers
    def _write_raw(metricFile, header, all_seed_metrics):
        metricFile.write(f"\n--- {header} ---\n")
        for si, seed_metrics in enumerate(all_seed_metrics):  # over seeds
            metricFile.write(f"\nSeed {si}\n")
            for fi, fold_metric in enumerate(seed_metrics):  # over folds
                metricFile.write(f"\n  Fold {fi}: {fold_metric}")

    def _write_summary(summaryFile, header, all_seed_metrics):
        meanMetric_all, stdMetric_all = metricSummer(all_seed_metrics, "test")

        summaryFile.write(f"\n--- {header} ---\n")
        summaryFile.write(f"MEAN METRICS {meanMetric_all}\n")
        summaryFile.write(f"STD METRICS {stdMetric_all}\n")

        return meanMetric_all, stdMetric_all

    # Preserve the order of subjectSplitList as inserted by tester.py
    trainSizes = sorted(set(val_metrics_by_n.keys()) | set(test_metrics_by_n.keys()))
    has_test = isinstance(test_metrics_by_n, dict) and len(test_metrics_by_n) > 0

    # raw metrics file
    metricFilePath = os.path.join(targetFolder, f"{dumpPrepend}_metrics.txt")
    with open(metricFilePath, "w") as metricFile:
        metricFile.write("RAW METRICS (GROUPED BY LEARNING-CURVE SIZE n)\n")
        metricFile.write("NOTE: In VAL stage, 'test' == CV validation fold.\n")
        metricFile.write("      In TEST stage, 'test' == final holdout test.\n")

        for n in trainSizes:
            metricFile.write(f"\n\n====================\nLEARNING CURVE n = {n}\n====================\n")

            if n in val_metrics_by_n:
                val_metrics = val_metrics_by_n[n]
                _write_raw(metricFile, "VALIDATION (CV)", val_metrics)
            else:
                metricFile.write("\n\n--- VALIDATION (CV) ---\n")
                metricFile.write("SKIPPED or NOT PROVIDED\n")

            if has_test and n in test_metrics_by_n:
                test_metrics = test_metrics_by_n[n]
                _write_raw(metricFile, "HOLDOUT TEST", test_metrics)
            else:
                metricFile.write("\n\n--- HOLDOUT TEST ---\n")
                metricFile.write("SKIPPED or NOT PROVIDED\n")

    # summary metrics file
    summaryFilePath = os.path.join(targetFolder, f"{dumpPrepend}_summaryMetrics.txt")
    with open(summaryFilePath, "w") as summaryMetricFile:
        summaryMetricFile.write("SUMMARY METRICS (GROUPED BY LEARNING-CURVE SIZE n)\n")
        summaryMetricFile.write("VAL: subject-level KFold on TRAIN split.\n")
        summaryMetricFile.write("TEST: final evaluation on HELD-OUT TEST subjects.\n")

        # collect per-n means for an overall aggregate
        val_means = []
        test_means = []

        REQ_KEYS = ["accuracy", "f1", "roc"]

        def _agg_dicts(dict_list):
            # drop empty/invalid dicts
            dict_list = [d for d in dict_list if isinstance(d, dict) and len(d) > 0]
            if len(dict_list) == 0:
                return None, None

            # keep only dicts that have required keys
            dict_list = [d for d in dict_list if all(k in d for k in REQ_KEYS)]
            if len(dict_list) == 0:
                return None, None

            mean_out, std_out = {}, {}
            for k in REQ_KEYS:
                vals = [d[k] for d in dict_list]
                mean_out[k] = float(np.mean(vals))
                std_out[k]  = float(np.std(vals))
            return mean_out, std_out

        for n in trainSizes:
            summaryMetricFile.write(f"\n\n====================\nLEARNING CURVE n = {n}\n====================\n")

            if n in val_metrics_by_n:
                val_metrics = val_metrics_by_n[n]
                mean_val, _ = _write_summary(summaryMetricFile, "VALIDATION (CV)", val_metrics)

                # append only if non-empty and has expected keys
                if isinstance(mean_val, dict) and all(k in mean_val for k in REQ_KEYS):
                    val_means.append(mean_val)
            else:
                summaryMetricFile.write("\n--- VALIDATION (CV) ---\n")
                summaryMetricFile.write("SKIPPED or NOT PROVIDED\n")

            if has_test and n in test_metrics_by_n:
                test_metrics = test_metrics_by_n[n]
                mean_test, _ = _write_summary(summaryMetricFile, "HOLDOUT TEST", test_metrics)

                # append only if non-empty and has expected keys
                if isinstance(mean_test, dict) and all(k in mean_test for k in REQ_KEYS):
                    test_means.append(mean_test)
            else:
                summaryMetricFile.write("\n--- HOLDOUT TEST ---\n")
                summaryMetricFile.write("SKIPPED or NOT PROVIDED\n")

        # ---- aggregated across ALL learning-curve n values (including -1) ----
        mean_val_alln, std_val_alln = _agg_dicts(val_means)
        mean_test_alln, std_test_alln = _agg_dicts(test_means)

        summaryMetricFile.write(f"\n\n====================\nLEARNING CURVE n = AVG_OVER_ALL_N\n====================\n")

        if mean_val_alln is not None:
            summaryMetricFile.write("\n--- VALIDATION (CV) ---\n")
            summaryMetricFile.write(f"MEAN METRICS {mean_val_alln}\n")
            summaryMetricFile.write(f"STD METRICS {std_val_alln}\n")
        else:
            summaryMetricFile.write("\n--- VALIDATION (CV) ---\n")
            summaryMetricFile.write("INSUFFICIENT VALID FOLDS/SEEDS TO AGGREGATE\n")

        if mean_test_alln is not None:
            summaryMetricFile.write("\n--- HOLDOUT TEST ---\n")
            summaryMetricFile.write(f"MEAN METRICS {mean_test_alln}\n")
            summaryMetricFile.write(f"STD METRICS {std_test_alln}\n")
        else:
            summaryMetricFile.write("\n--- HOLDOUT TEST ---\n")
            summaryMetricFile.write("INSUFFICIENT VALID FOLDS/SEEDS TO AGGREGATE\n")

    # hyperparams file
    hyperParamPath = os.path.join(targetFolder, f"{dumpPrepend}_hyperParams.txt")
    with open(hyperParamPath, "w") as hyperParamFile:
        for key in vars(hyperParams):
            hyperParamFile.write("\n{} : {}".format(key, vars(hyperParams)[key]))

    # torch save (single object)
    saveObj = {
        "val_metrics_by_n": val_metrics_by_n,
        "test_metrics_by_n": test_metrics_by_n if isinstance(test_metrics_by_n, dict) else {}
    }
    torch.save(saveObj, os.path.join(targetFolder, f"{dumpPrepend}.save"))
