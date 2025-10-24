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

from classification import evaluate, predict
from typing import Dict
from encoder import BertEncoder

import torch_directml, torch


def warn(*args, **kwargs):
    pass


import warnings

warnings.warn = warn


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

    n_jobs = -1
    keys, values = zip(*param_grid.items())
    param_combinations = [dict(zip(keys, v)) for v in itertools.product(*values)]
    results = []

    best = {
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

    return pd.concat(results), model


# %%
if __name__ == "__main__":

    task_2_name: Dict[str, str] = {
        # Operational outcomes
        "guo_los": "Long LOS",
        "guo_readmission": "30-Day Readmission",
        "guo_icu": "ICU Admission",
        # Anticipating lab test results
        "lab_thrombocytopenia": "Thrombocytopenia",
        "lab_hyperkalemia": "Hyperkalemia",
        "lab_hypoglycemia": "Hypoglycemia",
        "lab_hyponatremia": "Hyponatremia",
        "lab_anemia": "Anemia",
        # Assignment of new diagnoses
        "new_hypertension": "Hypertension",
        "new_hyperlipidemia": "Hyperlipidemia",
        "new_pancan": "Pancreatic Cancer",
        "new_celiac": "Celiac",
        "new_lupus": "Lupus",
        "new_acutemi": "Acute MI",
        # Anticipating chest x-ray findings
        "chexpert": "Chest X-Ray",
    }

    task_2_value_type: Dict[str, str] = {
        "new_pancan": "boolean",
        "new_celiac": "boolean",
        "new_lupus": "boolean",
        "new_acutemi": "boolean",
        "new_hypertension": "boolean",
        "new_hyperlipidemia": "boolean",
        "guo_los": "boolean",
        "guo_readmission": "boolean",
        "guo_icu": "boolean",
        "lab_thrombocytopenia": "multiclass",
        "lab_hyperkalemia": "multiclass",
        "lab_hypoglycemia": "multiclass",
        "lab_hyponatremia": "multiclass",
        "lab_anemia": "multiclass",
        "chexpert": "multilabel",
    }

    encoder_path = root_dir.joinpath(
        "data", "models", "bert_240_ki_thrust", "checkpoint-0"
    )
    encoder = BertEncoder(encoder_path, device=torch_directml.device())

    for task, task_name in task_2_name.items():
        if task != "chexpert":
            continue

        data_dir = root_dir.joinpath("data", "datasets", "EHRSHOT", task)
        save_dir = root_dir.joinpath("data", "results", "ehrshot_stats", task_name)

        data_splits = ["train.csv", "val.csv", "test.csv"]
        datas = {}

        for data_split in data_splits:
            data = pd.read_csv(data_dir.joinpath(data_split))
            data = data.iloc[:, 1:]

            if task_2_value_type[task] == "multilabel":
                target = (
                    data["value"]
                    .map(lambda value: list(f"{value:014b}"))
                    .apply(pd.Series)
                    .add_prefix("Y_")
                )

                is_positive = lambda value: value != 8192

            elif task_2_value_type[task] == "multiclass":
                is_positive = lambda value: value > 0
                target = pd.DataFrame({"Y_0": data["value"]})
            else:
                is_positive = lambda value: value
                target = pd.DataFrame({"Y_0": data["value"].astype(int)})
            data["is_positive"] = data["value"].apply(is_positive)

            encoding = encoder.encode(data["icd_codes"]).add_prefix("X_")

            data = pd.concat([data, encoding, target.astype(int)], axis=1)
            data = data.sample(frac=1, random_state=0).sort_values(by="is_positive")

            datas[data_split] = data

        for shuffle_seed in [0, 1, 2, 3, 4]:
            print(f"{shuffle_seed=}")

            data_train_full = (
                datas["train.csv"]
                .sample(frac=1, random_state=shuffle_seed)
                .sort_values(by="is_positive")
            )
            data_val_full = (
                datas["val.csv"]
                .sample(frac=1, random_state=shuffle_seed)
                .sort_values(by="is_positive")
            )
            data_test = datas["test.csv"]

            results = None
            for shot_size in [1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 128, -1]:
                if shuffle_seed != 0 and shot_size == -1:
                    print("skipping repeat of full train and val sets")
                    continue

                print(shot_size)

                data_train = data_train_full.groupby(
                    "is_positive", group_keys=False
                ).head(shot_size)
                data_val = data_val_full.groupby("is_positive", group_keys=False).head(
                    shot_size
                )

                X_cols = [col for col in data_train_full.columns if "X_" in col]
                Y_cols = [col for col in data_train_full.columns if "Y_" in col]

                # print(X_cols, Y_cols)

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

                X_train = data_train[X_cols]
                Y_train = data_train[Y_cols]

                X_val = data_val[X_cols]
                Y_val = data_val[Y_cols]

                X_test = data_test[X_cols]
                Y_test = data_test[Y_cols]

                for classifier_name, classifier in classifiers.items():
                    if classifier_name == "LogisticRegression" and task == "chexpert":
                        continue

                    print(classifier_name)
                    res, models = grid_search(
                        classifier["model"],
                        X_train,
                        Y_train,
                        X_val,
                        Y_val,
                        X_test,
                        Y_test,
                        classifier["param_grid"],
                        encoder_path.parent.name,
                    )

                    res["resample_seed"] = shuffle_seed
                    res["shot_size"] = shot_size

                    results = pd.concat([results, res])

                    # classifier_save_dir = save_dir.joinpath(
                    #     "classifiers", classifier_name, f"resample_seed_{shuffle_seed}"
                    # )
                    # classifier_save_dir.mkdir(parents=True, exist_ok=True)
                    # for task in ["mortality", "rehospitalization", "future_disease"]:
                    #     with open(
                    #         classifier_save_dir.joinpath(f"{task}.model"), "wb"
                    #     ) as file:
                    #         pickle.dump(models[task]["model"], file)

                results.to_csv(
                    save_dir.joinpath(f"stats_shuffle_seed_{shuffle_seed}.csv")
                )
                # break
# %%
