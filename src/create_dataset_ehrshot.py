# %%
import pandas as pd
from const import root_dir
import pickle

data_path = root_dir.joinpath("data", "EHRSHOT_ASSETS", "data", "ehrshot.csv")
data = pd.read_csv(data_path, index_col=0)
data_icd = data[data["code"].map(lambda code: "ICD" in code.upper())]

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


data_icd_mapped = data_icd.copy()

data_icd_mapped["mimic_code"] = data_icd_mapped["code"].map(
    lambda code: ehrshot_to_mimic_code(code)
)


# %%

should_be_done = data_icd_mapped["code"].map(lambda code: "ICD10PCS" in code)
is_done = data_icd_mapped["mimic_code"] != ""

data_missing = data_icd_mapped[should_be_done & ~is_done]
data_missing

# %%
code_types = data_icd["code"].map(lambda code: code.split("/")[0]).unique()
code_types

data_rem = data_icd_mapped[
    data_icd_mapped["code"].map(lambda code: code_types[2] in code)
]
data_rem
