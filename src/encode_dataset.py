# %%
from encoder import BertEncoder
import pandas as pd
import os
from const import root_dir

encoder_path = root_dir.joinpath("data", "models", "icbert_240", "checkpoint-5110")
model = BertEncoder(encoder_path)

model_name = encoder_path.parent.name

datasets = ["train.csv", "val.csv", "test.csv"]
for part in datasets:
    data = pd.read_csv(root_dir.joinpath("data", "datasets", "mimic-iv", part))

    encodings = model.encode(list(data["previous_diagnoses"].values))

    data_with_encodings = pd.concat([data, encodings.add_prefix("X_" + model_name + "_" )], axis=1)

    savepath = encoder_path.parent.joinpath("data_encodings")
    if not os.path.isdir(savepath):
        os.makedirs(savepath)

    data_with_encodings.to_csv(savepath.joinpath(part))
