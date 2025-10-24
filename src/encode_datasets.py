# %%
print("test1")
from encoder import BertEncoder, Pat2VecEncoder
import pandas as pd
import os
from const import root_dir

print("test2")
models_path = root_dir.joinpath("data", "models")

models = [
    p.name
    for p in models_path.iterdir()
    if "bert_" in p.name or "pat2vec_240" in p.name
]

print(models)
# %%

for model_name in models:
    if "bert_" in model_name:
        checkpoints = [
            p.name
            for p in models_path.joinpath(model_name).iterdir()
            if "checkpoint" in p.name
        ]
        checkpoints.sort(key=lambda x: int(x.split("-")[1]))
        encoder_path = models_path.joinpath(model_name, checkpoints[-1])
        model = BertEncoder(encoder_path)
    if "pat2vec_" in model_name:
        encoder_path = models_path.joinpath(model_name, "best.model")
        model = Pat2VecEncoder(str(encoder_path))

    # model_name = encoder_path.parent.name
    if "ki_thrust" in model_name:
        dataset_names = ["mimic_iv_2.2", "mimic_iv_2.2_full"]
    else:
        dataset_names = ["_".join(model_name.split("_")[2:])]
        dataset_names.append(dataset_names[-1] + "_full")
    print(dataset_names)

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
                continue

            datapath = root_dir.joinpath("data", "datasets", dataset_name, part)
            print(datapath)

            data = pd.read_csv(datapath)

            data["previous_diagnoses"] = data["previous_diagnoses"].fillna("")

            encodings = model.encode(list(data["previous_diagnoses"].values))

            data_with_encodings = pd.concat(
                [data, encodings.add_prefix("X_" + model_name + "_")], axis=1
            )

            if not os.path.isdir(savepath):
                os.makedirs(savepath)

            data_with_encodings.to_csv(savepath.joinpath(part))
