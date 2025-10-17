# %%
import pandas as pd
from const import root_dir
import pickle

data_path = root_dir.joinpath("data", "EHRSHOT_ASSETS", "data", "ehrshot.csv")
data = pd.read_csv(data_path, index_col=0)
data["start"] = pd.to_datetime(data["start"])
data["end"] = pd.to_datetime(data["end"])
data_icd = data[data["code"].map(lambda code: "ICD" in code.upper())].copy()

mimic_vocab_path = root_dir.joinpath("data", "datasets", "mimic_iv_2.2", "vocab.csv")
mimic_vocab = pd.read_csv(mimic_vocab_path, header=None)
# %%
icd_lookup = set(mimic_vocab[0])


def ehrshot_to_mimic_code(code: str):

    global icd_lookup
    if "ICD9Proc" in code:
        code = "p_09_" + code.split("/")[-1].replace(".", "")
        if code in icd_lookup:
            return code

    if "ICDO3" in code:
        split_char = "-" if "-" in code else "/"
        code = "d_10_" + code.split(split_char)[-1].replace(".", "")
        if code in icd_lookup:
            return code
        if code[:-1] in icd_lookup:
            return code[:-1]

    if "ICD10PCS" in code:
        code = "p_10_" + code.split("/")[-1].replace(".", "")
        if code in icd_lookup:
            return code

    return ""


data_icd["mimic_code"] = data_icd["code"].map(lambda code: ehrshot_to_mimic_code(code))


# %%

should_be_done = data_icd["code"].map(lambda code: "ICD10PCS" in code)
is_done = data_icd["mimic_code"] != ""

data_missing = data_icd[should_be_done & ~is_done]
data_missing

# %%
code_types = data_icd["code"].map(lambda code: code.split("/")[0]).unique()
code_types

data_rem = data_icd[data_icd["code"].map(lambda code: code_types[2] in code)]
data_rem

data_icd = data_icd[is_done]
# %%

task = "guo_icu"

task_label_path = root_dir.joinpath(
    "data", "EHRSHOT_ASSETS", "benchmark", task, "labeled_patients.csv"
)

task_labels = pd.read_csv(task_label_path)
task_labels["prediction_time"] = pd.to_datetime(task_labels["prediction_time"])


for index, row in task_labels.iterrows():
    # print(index, row)
    patient_id = row["patient_id"]
    prediction_time = row["prediction_time"]
    # print(patient_id, prediction_time)

    relevant_icd_data = (
        data_icd[
            (data_icd["patient_id"] == patient_id)
            & (data_icd["start"] <= prediction_time)
        ]
        .sort_values(by="start")
        .copy()
    )

    relevant_icd_data.loc[relevant_icd_data["visit_id"].notna(), "mimic_code"] = (
        relevant_icd_data.loc[relevant_icd_data["visit_id"].notna(), "mimic_code"]
        + " [SEP]"
    )

    # print(relevant_icd_data)
    icd_codes = " ".join(relevant_icd_data["mimic_code"])[:-6].strip()

    task_labels.loc[index, "icd_codes"] = icd_codes
