# %%
from sklearn.multioutput import MultiOutputClassifier
from sklearn.ensemble import RandomForestClassifier
from encoder import BertEncoder
import pickle
import pandas as pd
import numpy as np
import shap
import pickle
from const import root_dir
import torch_directml


encoder = BertEncoder(
    root_dir.joinpath("data", "models", "bert_240_mimic_iv_2.2", "checkpoint-115800"),
    device=torch_directml.device(),
)

with open(
    root_dir.joinpath(
        "data",
        "results",
        "ehrshot_stats",
        "bert_240_mimic_iv_2.2",
        "Chest X-Ray",
        "-1_shot",
        "classifiers",
        "RandomForest",
        "shuffle_seed_4",
        "shot_size_-1",
        "best_model.pkl",
    ),
    "rb",
) as f:
    clf = pickle.load(f)
    assert isinstance(clf, RandomForestClassifier)

data = pd.read_csv(
    root_dir.joinpath("data", "datasets", "EHRSHOT", "chexpert", "val.csv")
)


target = (
    data["value"]
    .map(lambda value: list(f"{value:014b}"))
    .apply(pd.Series)
    .add_prefix("Y_")
)

data = pd.concat([data, target], axis=1)
# %%

clf_cols = [col for col in data if "Y_" in col]


def predict_proba(texts):
    texts = list(texts)

    embeddings = encoder.encode(texts, batch_size=32)
    embedding_cols = [f"X_{dim}" for dim in range(len(embeddings.columns))]

    embeddings = embeddings.set_axis(embedding_cols, axis=1)

    probas = np.array(clf.predict_proba(embeddings))[:, :, 1].T

    probas_df = pd.DataFrame(probas, columns=clf_cols)

    return probas_df


res = predict_proba(data["icd_codes"].values)


# %%
explainer = shap.Explainer(
    predict_proba, encoder.tokenizer, batch_size=32, output_names=clf_cols
)
shap_values = explainer(data["icd_codes"][180:])
# shap.plots.text(shap_values[0])
# %%
# shap.plots.text(shap_values[1])

save_path = root_dir.joinpath("data", "results", "ehrshot_stats", "shap")
save_path.mkdir(parents=True, exist_ok=True)

with open(save_path.joinpath("forest.pkl"), "wb") as f:
    pickle.dump(shap_values, f)


# %%
import shap
from const import root_dir
import pickle

save_path = root_dir.joinpath("data", "results", "ehrshot_stats", "shap")
save_path.mkdir(parents=True, exist_ok=True)

with open(save_path.joinpath("forest.pkl"), "rb") as f:
    shap_values = pickle.load(f)
# %%

shap.plots.text(shap_values[151])

# %%
html = shap.plots.text(shap_values[151], display=False)
with open("shap_text_explanation.html", "w", encoding="utf-8") as f:
    f.write(html)
