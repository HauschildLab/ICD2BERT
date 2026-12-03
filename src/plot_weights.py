# %%
import pickle
import matplotlib.pyplot as plt
from sklearn.multioutput import MultiOutputClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
import numpy as np

# with open("/work/scratch/jh58bohy/restored_4/bert-for-medical-data/data/results/classification_stats/ki_thrust/future_disease/ki_thrust/categorical/classifiers/RandomForest/resample_seed_0/best_model.pkl", "rb") as f:
#     model_log = pickle.load(f)
#     assert isinstance(model_log, MultiOutputClassifier)

with open(
    "/work/scratch/jh58bohy/restored_4/bert-for-medical-data/data/results/classification_stats/ki_thrust/future_disease/ki_thrust/categorical/classifiers/RandomForest/resample_seed_42/best_model.pkl",
    "rb",
) as f:
    model_forest = pickle.load(f)
    assert isinstance(model_forest, MultiOutputClassifier)

# with open("./data/results/best_models_new/ki-thrust/future_disease/categorical_forest.model", "rb") as f:
#     model_forest_ki = pickle.load(f)
#     assert isinstance(model_forest_ki, MultiOutputClassifier)

# with open("./data/results/best_models_future_disease/bert_240_mimic_forest.model", "rb") as f:
#     model_bert_logreg = pickle.load(f)
#     assert isinstance(model_forest, MultiOutputClassifier)

# %%


def make_picture(array: np.ndarray, title=None, save_name=None, ylabel=None):
    plt.imshow(array, aspect=array.shape[1] / array.shape[0], interpolation="nearest")
    plt.colorbar()
    plt.title(title)
    plt.xlabel("Classification [Future Disease A-Z]")
    if ylabel:
        plt.ylabel(ylabel)
    else:
        plt.ylabel("Input Data [ICD Categories A-Z]")
    if save_name:
        plt.savefig(
            f"/work/scratch/jh58bohy/restored_4/bert-for-medical-data/data/results/tables_and_figures/{save_name}.pdf",
            bbox_inches="tight",
        )
        plt.savefig(
            f"/work/scratch/jh58bohy/restored_4/bert-for-medical-data/data/results/tables_and_figures/{save_name}.png",
            bbox_inches="tight",
        )
    plt.show()


# log_array = []

# for i, est in enumerate(model_log.estimators_[2:]):
#     assert isinstance(est, LogisticRegression)
#     log_array.append(est.coef_[0])
# log_array = np.array(log_array)
# log_array = log_array.T / np.abs(log_array).T.max(axis=0)

for_array = []

for est in model_forest.estimators_:
    assert isinstance(est, RandomForestClassifier)
    for_array.append(est.feature_importances_)
for_array = np.array(for_array)
for_array = for_array.T / np.abs(for_array).T.max(axis=0)

# for_array_ki = []
# for est in model_forest_ki.estimators_[0:]:
#     assert isinstance(est, RandomForestClassifier)
#     for_array_ki.append(est.feature_importances_)
# for_array_ki = np.array(for_array_ki)
# for_array_ki = for_array_ki.T / np.abs(for_array_ki).T.max(axis=0)


# bert_array = []

# for i, est in enumerate(model_bert_logreg.estimators_[2:]):
#     assert isinstance(est, RandomForestClassifier)
#     bert_array.append(est.feature_importances_)
# bert_array = np.array(bert_array)
# bert_array = bert_array.T / np.abs(bert_array).T.max(axis=0)

# make_picture(
#     log_array,
#     title="MIMIC Logistic Regression Weights",
#     save_name="weights_log_categotical_mimic",
# )
make_picture(
    for_array,
    title="Ki-Thrust Random Forest Feature Importance",
    save_name="weights_forest_categotical_ki_thurst",
)

# make_picture(
#     for_array_ki,
#     title="Ki-Thrust Random Forest Feature Importance",
#     save_name="weights_forest_categotical_ki-thrust",
# )

# make_picture(
#     bert_array,
#     title="MIMIC Random Forest Feature Importance bert_240_mimic",
#     ylabel="Input Data [Bert Encoding]",
#     save_name="weights_forest_bert_mimic",
# )


# %%

morts = [
    "./data/results/best_models_with_cut/mort/categorical_forest.model",
    "./data/results/best_models_new/ki-thrust/mort/categorical_forest.model",
]

rehosps = [
    "./data/results/best_models_with_cut/rehosp/categorical_forest.model",
    "./data/results/best_models_new/ki-thrust/rehosp/categorical_forest.model",
]


feats = []


for i, path in enumerate(morts + rehosps):
    print(path)
    with open(path, "rb") as f:
        model = pickle.load(f)
        assert isinstance(model, MultiOutputClassifier)

    est = model.estimators_[i // 2]
    assert isinstance(est, RandomForestClassifier)
    feats.append(est.feature_importances_)

feats = np.array(feats).T

feats /= feats.max(axis=0, keepdims=True)


plt.xticks(
    range(4),
    labels=[
        "mortality mimic",
        "mortality ki-thrust",
        "rehosp mimic",
        "rehosp ki-thrust",
    ],
    rotation=90,
)
make_picture(
    feats,
    "Mortality and Rehospitalization Feature Importance",
    "mort_rehosp_feature_imp",
)
# %%

import pandas as pd

icd_groups = pd.read_csv("./data/icd_categories.csv")
icd_groups

icd_groups["Mimic Future Disease"] = np.mean(for_array, axis=1)
icd_groups["Ki-Thrust Future Disease"] = np.mean(for_array_ki, axis=1)
icd_groups[
    [
        "Mimic Mortality",
        "Ki-Thrust Mortality",
        "Mimic Rehospitalization",
        "Ki-Thrust Rehospitalization",
    ]
] = feats
for_strongest_cats = np.argsort(icd_groups["Mimic Future Disease"])[::-1]
icd_groups.loc[for_strongest_cats]
# https://www.icd10data.com/ICD10CM/Codes/Z00-Z99/Z77-Z99
# https://www.icd10data.com/ICD10CM/Codes/I00-I99/I10-I1A
# https://www.icd10data.com/ICD10CM/Codes/E00-E89/E70-E88

# rehosp adjustment mimic
# proc only
# 1 and 2 number only
# average importance mort rehosp
# dataset diagramm

# %%

cols = icd_groups.columns.values[1:]
cols

cats_dict = {
    cat: (icd_groups["categories"][np.argsort(icd_groups[cat])[::-1]]).values
    for cat in cols
}

best_cats = pd.DataFrame.from_dict(cats_dict)
best_cats

# %%

best_cats.head(10).to_latex("./data/results/out_tables/feat_imp_table.tex", index=False)
