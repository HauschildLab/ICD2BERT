# %%
from encoder import (
    BertEncoder,
    Pat2VecEncoder,
    BehrtEncoder,
    CategoricalEncoder,
    CategoricalEncoder_v2,
)
import pandas as pd
import os
from const import root_dir
import torch

print(f"{torch.cuda.is_available()=}")

models_path = root_dir.joinpath("data", "models")

models = [
    p.name
    for p in models_path.iterdir()
    if p.is_dir()
    # if "bert_" in p.name or "pat2vec_240" in p.name
]
models.append("categorical_v2")

print(models)
# %%

for model_name in models:
    is_behrt = False
    model = None
    if "beHrt" in model_name or "med-bert" in model_name:
        is_behrt = True
        model = BehrtEncoder(models_path.joinpath(model_name, "checkpoint-55700"))

    elif "pat2vec_base" in model_name:
        model = Pat2VecEncoder(
            str(models_path.joinpath(model_name, "pat2vec_dim10.model"))
        )
    elif "bert_" in model_name:
        checkpoints = [
            p.name
            for p in models_path.joinpath(model_name).iterdir()
            if "checkpoint" in p.name
        ]
        checkpoints.sort(key=lambda x: int(x.split("-")[1]))
        encoder_path = models_path.joinpath(model_name, checkpoints[-1])
        model = BertEncoder(encoder_path)
    elif "pat2vec_" in model_name:
        encoder_path = models_path.joinpath(model_name, "best.model")
        model = Pat2VecEncoder(str(encoder_path))
    elif "categorical_v2" in model_name:
        model = CategoricalEncoder_v2(models_path.joinpath("categorical"))
    elif "categorical" in model_name:
        model = CategoricalEncoder(
            models_path.joinpath(model_name, "icd_categories.csv")
        )

    if (
        "ki_thrust" in model_name
        or "pat2vec_base" in model_name
        or "_sep_" in model_name
        or "categorical" in model_name
        or is_behrt
    ):
        dataset_names = ["mimic_iv_2.2", "mimic_iv_2.2_full"]
    else:
        dataset_names = ["_".join(model_name.split("_")[2:])]
        dataset_names.append(dataset_names[-1] + "_full")
    if dataset_names[0] == "":
        print("using default fallback dataset")
        dataset_names = ["mimic_iv_2.2", "mimic_iv_2.2_full"]

    print(model_name)
    print(dataset_names, "\n" * 3)

    for dataset_name in dataset_names:
        datasets = ["train.csv", "val.csv", "test.csv"]
        for part in datasets:

            savepath = root_dir.joinpath(
                "data",
                "datasets",
                dataset_name,
                "encoded",
                "_".join(
                    model_name.split("_")[: 2 if "ki_thrust" not in model_name else 4]
                ),
            )

            if savepath.joinpath(part).exists():
                print("already encoded, skipping")
                continue

            datapath = root_dir.joinpath("data", "datasets", dataset_name, part)
            print(datapath)

            data = pd.read_csv(datapath)

            data["previous_diagnoses"] = data["previous_diagnoses"].fillna("")

            if not is_behrt:
                encodings = model.encode(list(data["previous_diagnoses"].values))
            else:
                encodings = model.encode(
                    data["previous_diagnoses"],
                    data["age_ids"],
                    data["pos_ids"],
                    data["seg_ids"],
                    data["alt_seg_ids"],
                )

            data_with_encodings = pd.concat(
                [data, encodings.add_prefix("X_" + model_name + "_")], axis=1
            )

            if not os.path.isdir(savepath):
                os.makedirs(savepath)

            data_with_encodings.to_csv(savepath.joinpath(part))
