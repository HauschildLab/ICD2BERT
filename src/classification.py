# %%
import sys
import pickle
import itertools
import numpy as np
import pandas as pd
from tqdm import tqdm
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.multioutput import MultiOutputClassifier
from sklearn.metrics import (
    f1_score,
    accuracy_score,
    roc_auc_score,
    precision_score,
    recall_score,
    matthews_corrcoef,
)
from sklearn.model_selection import train_test_split
from sklearn.utils import resample

from const import root_dir


class ConvergenceWarning(Warning):
    def warn(self, *args, **kwargs):
        if hasattr(self, "printed"):
            return

        self.printed = True
        print("custom convergence warning")


def apply_to_cols(funk, y_true: np.ndarray, y_pred: np.ndarray, **kwargs):
    cols = range(y_pred.shape[1])
    return [funk(y_true[:, i], y_pred[:, i], **kwargs) for i in cols]


def evaluate(
    Y_pred, Y_true: pd.DataFrame, threshold=0.5, index="results", index_names=None
):
    col_names = Y_true.columns
    metrics = ["f1", "acc", "precision", "recall", "auc-roc", "mcc"]

    all_cols = [met + "_" + colname for met in metrics for colname in col_names]
    metric_cols = {
        met: [met + "_" + colname for colname in col_names] for met in metrics
    }

    Y_true = np.array(Y_true)

    results = pd.DataFrame(
        columns=all_cols,
        index=pd.MultiIndex.from_tuples([index], names=index_names),
    )

    results.loc[results.index[0], metric_cols["f1"]] = f1_score(
        Y_true,
        Y_pred > threshold,
        average=None,
        zero_division=0,
    )

    accs = apply_to_cols(accuracy_score, Y_true, Y_pred > threshold)
    results.loc[results.index[0], metric_cols["acc"]] = accs

    precisions = apply_to_cols(
        precision_score, Y_true, Y_pred > threshold, zero_division=0
    )
    results.loc[results.index[0], metric_cols["precision"]] = precisions

    recalls = apply_to_cols(recall_score, Y_true, Y_pred > threshold, zero_division=0)
    results.loc[results.index[0], metric_cols["recall"]] = recalls

    results.loc[results.index[0], metric_cols["auc-roc"]] = roc_auc_score(
        Y_true,
        Y_pred,
        average=None,
    )

    mccs = apply_to_cols(matthews_corrcoef, Y_true, Y_pred > threshold)
    results.loc[results.index[0], metric_cols["mcc"]] = mccs

    return results


def predict(model, X):
    probs = model.predict_proba(X)

    for i, table in enumerate(probs):
        if len(table[0]) == 1:
            new_table = [[val[0], 1 - val[0]] for val in table]
            probs[i] = new_table

    return np.array(model.predict(X)), np.array(probs)[:, :, 1].T


def grid_search(
    base_model,
    X_train,
    Y_train: pd.DataFrame,
    X_val,
    Y_val,
    X_test,
    Y_test,
    param_grid: dict,
    encoding="encoding",
    model_selection_metric: str = "mcc",
):

    n_jobs = len(Y_train.columns)
    keys, values = zip(*param_grid.items())
    param_combinations = [dict(zip(keys, v)) for v in itertools.product(*values)]
    results = []

    best_mortality = {
        "model": None,
        "params": None,
        "metric": -np.inf,
    }
    best_rehospitalization = {
        "model": None,
        "params": None,
        "metric": -np.inf,
    }
    best_future_disease = {
        "model": None,
        "params": None,
        "metric": -np.inf,
    }

    for params in tqdm(param_combinations, desc=base_model.__name__ + " " + encoding):

        if base_model == LogisticRegression:
            model = MultiOutputClassifier(base_model(**params), n_jobs=n_jobs)
        else:
            model = base_model(n_jobs=n_jobs, **params)

        model = model.fit(X_train, Y_train)

        _, prob_train = predict(model, X_train.values)
        _, prob_val = predict(model, X_val.values)

        stats_train = evaluate(
            prob_train,
            Y_train,
            index=["train", encoding, base_model.__name__],
            index_names=["dataset", "encoding", "model"],
        )
        stats_val = evaluate(
            prob_val,
            Y_val,
            index=["val", encoding, base_model.__name__],
            index_names=["dataset", "encoding", "model"],
        )

        for key, value in params.items():
            stats_train.at[stats_train.index[0], key] = value
            stats_val.at[stats_val.index[0], key] = value
        results.append(stats_train)
        results.append(stats_val)

        if "mortality" in Y_train.columns:
            mortality_metric = stats_val[f"{model_selection_metric}_mortality"].values[
                0
            ]
            if mortality_metric > best_mortality["metric"]:
                best_mortality["metric"] = mortality_metric
                best_mortality["model"] = model
                best_mortality["params"] = params

        if "mortality" in Y_train.columns:
            rehospitalization_metric = stats_val[
                f"{model_selection_metric}_rehospitalization"
            ].values[0]
            if rehospitalization_metric > best_rehospitalization["metric"]:
                best_rehospitalization["metric"] = rehospitalization_metric
                best_rehospitalization["model"] = model
                best_rehospitalization["params"] = params

        if "A" in Y_train.columns:
            fd_cols = [
                col
                for col in stats_val.columns
                if (
                    col.startswith(f"{model_selection_metric}_")
                    and len(col) == len(model_selection_metric) + 2
                )
            ]
            fd_metric = stats_val[fd_cols].mean(axis=1).values[0]
            if fd_metric > best_future_disease["metric"]:
                best_future_disease["metric"] = fd_metric
                best_future_disease["model"] = model
                best_future_disease["params"] = params

    if best_mortality["model"] is not None:
        _, prob_mort = predict(best_mortality["model"], X_test.values)
        stats_mort = evaluate(
            prob_mort,
            Y_test,
            index=["test", encoding, f"{base_model.__name__} Best Mortality"],
            index_names=["dataset", "encoding", "model"],
        )
        for key, value in best_mortality["params"].items():
            stats_mort.at[stats_mort.index[0], key] = value
        results.append(stats_mort)

    if best_rehospitalization["model"] is not None:
        _, prob_rehosp = predict(best_rehospitalization["model"], X_test.values)
        stats_rehosp = evaluate(
            prob_rehosp,
            Y_test,
            index=["test", encoding, f"{base_model.__name__} Best Rehospitalization"],
            index_names=["dataset", "encoding", "model"],
        )
        for key, value in best_rehospitalization["params"].items():
            stats_rehosp.at[stats_rehosp.index[0], key] = value
        results.append(stats_rehosp)

    if best_future_disease["model"] is not None:
        _, prob_fd = predict(best_future_disease["model"], X_test.values)
        stats_fd = evaluate(
            prob_fd,
            Y_test,
            index=["test", encoding, f"{base_model.__name__} Best Future Disease"],
            index_names=["dataset", "encoding", "model"],
        )
        for key, value in best_future_disease["params"].items():
            stats_fd.at[stats_fd.index[0], key] = value
        results.append(stats_fd)

    best_models = {
        "mortality": best_mortality,
        "rehospitalization": best_rehospitalization,
        "future_disease": best_future_disease,
    }

    for df in results:
        assert isinstance(df, pd.DataFrame)
        if df.isnull().values.any():
            # mask = df.isna().any()
            # nacols = [col for col, cond in zip(df.columns, mask) if cond]
            with pd.option_context("future.no_silent_downcasting", True):
                df = df.fillna(-1).infer_objects(copy=False)
            # print(df[nacols])

    return pd.concat(results), best_models


# %%
if __name__ == "__main__":

    data_dir = root_dir.joinpath("data", "datasets")
    save_dir = root_dir.joinpath("data", "results", "classification_stats")

    encoding_paths_mimic = [
        path
        for taskpath in data_dir.iterdir()
        if taskpath.joinpath("encoded").exists()
        for path in taskpath.joinpath("encoded").iterdir()
        if "ki_thrust" != taskpath.name
    ]

    encoding_paths_ki_thrust = [
        path
        for taskpath in data_dir.joinpath("ki_thrust").iterdir()
        for path in taskpath.iterdir()
    ]

    encoding_paths = encoding_paths_mimic + encoding_paths_ki_thrust
    print(f"{len(encoding_paths)=}")
    resample_seeds = range(10)

    if len(sys.argv) == 3:
        encoding_number = int(sys.argv[1])
        encoding_paths = [encoding_paths[encoding_number]]
        resample_seeds = [int(sys.argv[2])]
        print(f"USING ENCODING: {encoding_paths[0]}\nUSING SEED: {resample_seeds[0]}")
        print(f"job count = n_jobs")
        print(f"all multioutput")

    for encoding_path in encoding_paths:
        print(encoding_path)
        encoding = encoding_path.name
        dataset_name = encoding_path.parent.parent.name

        encoding_save_dir = save_dir.joinpath(dataset_name)
        if dataset_name == "ki_thrust":
            encoding_save_dir = encoding_save_dir.joinpath(encoding_path.parent.name)
        encoding_save_dir = encoding_save_dir.joinpath(encoding)

        data_train_default = pd.read_csv(encoding_path.joinpath("train.csv"))
        data_val = pd.read_csv(encoding_path.joinpath("val.csv"))
        data_test = pd.read_csv(encoding_path.joinpath("test.csv"))

        X_cols = [col for col in data_train_default.columns if encoding in col]

        Y_cols = ["rehospitalization", "mortality"] + list(
            "ABCDEFGHIJKLMNOPQRSTUVXYZ0123456789"
        )
        Y_cols = [col for col in Y_cols if col in data_train_default.columns]
        print(X_cols, Y_cols)

        results = None

        classifiers = {
            "LogisticRegression": {
                "model": LogisticRegression,
                "param_grid": {
                    "C": [0.01, 0.1, 1, 10, 100],
                    "penalty": ["l1", "l2"],
                    "fit_intercept": [True, False],
                    "solver": ["saga"],
                    "class_weight": ["balanced"],
                    "max_iter": [200],
                },
            },
            "RandomForest": {
                "model": RandomForestClassifier,
                "param_grid": {
                    "n_estimators": [10, 25, 50, 100, 250],
                    "max_depth": [2, 5, 10, None],  # max depth none
                    "class_weight": ["balanced"],
                },
            },
        }

        for resample_seed in resample_seeds:

            data_train = resample(
                data_train_default,
                replace=True,
                n_samples=len(data_train_default),
                random_state=resample_seed,
            )

            X_train = data_train[X_cols]
            Y_train = data_train[Y_cols]

            X_val = data_val[X_cols]
            Y_val = data_val[Y_cols]

            X_test = data_test[X_cols]
            Y_test = data_test[Y_cols]

            for classifier in classifiers.keys():

                print(classifier)
                res, models = grid_search(
                    classifiers[classifier]["model"],
                    X_train,
                    Y_train,
                    X_val,
                    Y_val,
                    X_test,
                    Y_test,
                    classifiers[classifier]["param_grid"],
                    encoding,
                )
                res["resample_seed"] = resample_seed

                results = pd.concat([results, res])

                classifier_save_dir = encoding_save_dir.joinpath(
                    "classifiers", classifier, f"resample_seed_{resample_seed}"
                )
                classifier_save_dir.mkdir(parents=True, exist_ok=True)
                for task in ["mortality", "rehospitalization", "future_disease"]:
                    with open(
                        classifier_save_dir.joinpath(f"{task}.model"), "wb"
                    ) as file:
                        pickle.dump(models[task]["model"], file)

            results.to_csv(
                encoding_save_dir.joinpath(f"stats_resample_seed_{resample_seed}.csv")
            )
        # break
# %%
