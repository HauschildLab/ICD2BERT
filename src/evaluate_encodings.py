# %%
import os
import pickle
import itertools
import numpy as np
import pandas as pd
from tqdm import tqdm
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
from sklearn.multioutput import MultiOutputClassifier
from sklearn.metrics import (
    f1_score,
    accuracy_score,
    roc_auc_score,
    precision_score,
    recall_score,
    matthews_corrcoef,
)
from const import root_dir
from pathlib import Path


def apply_to_cols(funk, y_true: np.ndarray, y_pred: np.ndarray, **kwargs):
    cols = range(y_pred.shape[1])
    return [funk(y_true[:, col], y_pred[:, col], **kwargs) for col in cols]


def evaluate(
    Y_pred: np.ndarray,
    Y_true: np.ndarray,
    threshold=0.5,
    index="results",
    index_names=None,
):
    col_names = Y_true.columns
    metrics = ["f1", "acc", "precision", "recall", "auc-roc", "mcc"]

    all_cols = [metric + "_" + colname for metric in metrics for colname in col_names]
    metric_cols = {
        metric: [metric + "_" + colname for colname in col_names] for metric in metrics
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

    accuracies = apply_to_cols(accuracy_score, Y_true, Y_pred > threshold)
    results.loc[results.index[0], metric_cols["acc"]] = accuracies

    precisions = precision_score(
        Y_true, Y_pred > threshold, average=None, zero_division=0
    )
    results.loc[results.index[0], metric_cols["precision"]] = precisions

    recalls = recall_score(Y_true, Y_pred > threshold, average=None, zero_division=0)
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
    probabilities = model.predict_proba(X)

    for i, table in enumerate(probabilities):
        if len(table[0]) == 1:
            new_table = [[val[0], 1 - val[0]] for val in table]
            probabilities[i] = new_table

    return np.array(model.predict(X)), np.array(probabilities)[:, :, 1].T


def grid_search(
    base_model,
    X_train,
    Y_train,
    X_val,
    Y_val,
    X_test,
    Y_test,
    param_grid: dict,
    encoding="encoding",
    model_selection_metric: str = "mcc",
):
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

    for params in tqdm(param_combinations[:1]):

        model = MultiOutputClassifier(base_model(**params), n_jobs=-1).fit(
            X_train.values, Y_train
        )

        _, prob_train = predict(model, X_train)
        _, prob_val = predict(model, X_val)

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

        mortality_metric = stats_val[f"{model_selection_metric}_mortality"].values[0]
        if mortality_metric > best_mortality["metric"]:
            best_mortality["metric"] = mortality_metric
            best_mortality["model"] = model
            best_mortality["params"] = params

        rehospitalization_metric = stats_val[
            f"{model_selection_metric}_rehospitalization"
        ].values[0]
        if rehospitalization_metric > best_rehospitalization["metric"]:
            best_rehospitalization["metric"] = rehospitalization_metric
            best_rehospitalization["model"] = model
            best_rehospitalization["params"] = params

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

    _, prob_mort = predict(best_mortality["model"], X_test)
    stats_mort = evaluate(
        prob_mort,
        Y_test,
        index=["test", encoding, f"{base_model.__name__} Best Mortality"],
        index_names=["dataset", "encoding", "model"],
    )
    for key, value in best_mortality["params"].items():
        stats_mort.at[stats_mort.index[0], key] = value
    results.append(stats_mort)

    _, prob_rehosp = predict(best_rehospitalization["model"], X_test)
    stats_rehosp = evaluate(
        prob_rehosp,
        Y_test,
        index=["test", encoding, f"{base_model.__name__} Best Rehospitalization"],
        index_names=["dataset", "encoding", "model"],
    )
    for key, value in best_rehospitalization["params"].items():
        stats_rehosp.at[stats_rehosp.index[0], key] = value
    results.append(stats_rehosp)

    _, prob_fd = predict(best_future_disease["model"], X_test)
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

    return pd.concat(results), best_models


def evaluate_encodings(encoding_dir: Path, model_selection_metric: str = "mcc"):
    save_dir = encoding_dir.parent.joinpath("results")
    results = None
    encoding_name = encoding_dir.parent.name

    data_train = pd.read_csv(encoding_dir.joinpath("train.csv"))
    data_val = pd.read_csv(encoding_dir.joinpath("val.csv"))
    data_test = pd.read_csv(encoding_dir.joinpath("test.csv"))

    X_cols = [col for col in data_train.columns if col.startswith("X_")]
    potential_Y_cols = ["mortality", "rehospitalization"] + list(
        "ABCDEFGHIJKLMNOPQRSTUVXYZ"
    )
    Y_cols = [col for col in potential_Y_cols if col in data_train.columns]

    X_train = data_train[X_cols]
    Y_train = data_train[Y_cols]

    X_val = data_val[X_cols]
    Y_val = data_val[Y_cols]

    X_test = data_test[X_cols]
    Y_test = data_test[Y_cols]

    param_grid_log = {
        "C": [0.01, 0.1, 1, 10, 100],
        "penalty": ["l1", "l2"],
        "fit_intercept": [True, False],
        "solver": ["saga"],
        "class_weight": ["balanced"],
        "max_iter": [200],
    }

    print("logreg")
    res_log, models_log = grid_search(
        LogisticRegression,
        X_train,
        Y_train,
        X_val,
        Y_val,
        X_test,
        Y_test,
        param_grid_log,
        encoding_name,
        model_selection_metric=model_selection_metric,
    )
    results = pd.concat([results, res_log])

    classifier_save_dir = save_dir.joinpath("classifiers", "LogisticRegression")
    classifier_save_dir.mkdir(parents=True, exist_ok=True)
    for task in ["mortality", "rehospitalization", "future_disease"]:
        with open(classifier_save_dir.joinpath(f"{task}.model"), "wb") as file:
            pickle.dump(models_log[task]["model"], file)

    param_grid_forest = {
        "n_estimators": [25, 50, 100],
        "max_depth": [2, 5, 10],
        "max_features": ["sqrt", "log2"],
        "class_weight": ["balanced"],
    }

    print("forest")
    res_forest, models_forest = grid_search(
        RandomForestClassifier,
        X_train,
        Y_train,
        X_val,
        Y_val,
        X_test,
        Y_test,
        param_grid_forest,
        encoding_name,
    )

    results = pd.concat([results, res_forest])

    classifier_save_dir = save_dir.joinpath("classifiers", "RandomForestClassifier")
    classifier_save_dir.mkdir(parents=True, exist_ok=True)
    for task in ["mortality", "rehospitalization", "future_disease"]:
        with open(classifier_save_dir.joinpath(f"{task}.model"), "wb") as file:
            pickle.dump(models_forest[task]["model"], file)

    param_grid_ada = {
        "n_estimators": [25, 50, 100],
        "learning_rate": [0.0001, 0.001, 0.01, 0.1, 1, 10],
    }

    print("ada")
    res_ada, models_ada = grid_search(
        AdaBoostClassifier,
        X_train,
        Y_train,
        X_val,
        Y_val,
        X_test,
        Y_test,
        param_grid_ada,
        encoding_name,
    )

    results = pd.concat([results, res_ada])

    classifier_save_dir = save_dir.joinpath("classifiers", "AdaptiveBoosting")
    classifier_save_dir.mkdir(parents=True, exist_ok=True)
    for task in ["mortality", "rehospitalization", "future_disease"]:
        with open(classifier_save_dir.joinpath(f"{task}.model"), "wb") as file:
            pickle.dump(models_ada[task]["model"], file)

    results.to_csv(save_dir.joinpath("results.csv"))


if __name__ == "__main__":
    np.random.seed(0)
    res = evaluate_encodings(
        root_dir.joinpath("data", "models", "icbert_240", "encoding")
    )
# %%
