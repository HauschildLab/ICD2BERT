# %%
import pandas as pd
from const import root_dir
import re
from encoder import CategoricalEncoder, CategoricalEncoder_v2

# capture = None


def create_dataset_variations():
    # global capture
    mimic_version = "mimic_iv_2.2"
    dataset_path = root_dir.joinpath("data", "datasets", mimic_version)
    train_base = pd.read_csv(dataset_path.joinpath("train.csv"))
    val_base = pd.read_csv(dataset_path.joinpath("train.csv"))
    test_base = pd.read_csv(dataset_path.joinpath("test.csv"))
    vocab = pd.read_csv(dataset_path.joinpath("vocab.csv"), header=None, names=["base"])

    # bert-for-medical-data/data/models/categorical/icd_categories.csv
    cat = CategoricalEncoder(
        root_dir.joinpath("data", "models", "categorical", "icd_categories.csv")
    )
    cat_v2 = CategoricalEncoder_v2(root_dir.joinpath("data", "models", "categorical"))

    # capture = vocab, cat, cat_v2

    # print("gottem")
    vocab["categories"] = vocab["base"].map(
        lambda code: (
            cat.encode([code]).idxmax(axis=1).item()
            if cat.encode([code]).max(axis=None) == 1
            else ""
        )
    )

    vocab["categories_v2"] = vocab["base"].map(
        lambda code: (
            cat_v2.encode([code]).idxmax(axis=1).item()
            if cat_v2.encode([code]).max(axis=None) == 1
            else ""
        )
    )

    # icd_categories = pd.read_csv(
    #     root_dir.joinpath("data", "models", "categorical", "icd_categories.csv")
    # )

    # icd_categories["categories"] = icd_categories["categories"].map(lambda x: x[5:])

    # icd_categories["letter"] = icd_categories["categories"].map(lambda x: x[0])
    # icd_categories["start_num"] = (
    #     icd_categories["categories"].map(lambda x: x[1:3]).astype(int)
    # )
    # icd_categories["end_num"] = (
    #     icd_categories["categories"].map(lambda x: x[5:7]).astype(int)
    # )

    # icd_category_map = dict()

    # for _, row in icd_categories.iterrows():
    #     for i in range(row["start_num"], row["end_num"] + 1):
    #         icd_category_map[f'{row["letter"]}{i:02d}'] = row["categories"]

    # vocab["categories"] = vocab["base"].map(
    #     lambda code: icd_category_map.get(code[5:8], "") if "d_10_" in code else ""
    # )

    vocab["diags"] = vocab["base"].map(lambda code: code if "d_" in code else "")
    vocab["icd_10"] = vocab["base"].map(lambda code: code if "_10_" in code else "")
    vocab["diag_10"] = vocab["base"].map(lambda code: code if "d_10_" in code else "")

    vocab["diag_cut_3"] = vocab["base"].map(
        lambda code: code[:8] if "d_" in code else ""
    )
    vocab["diag_cut_2"] = vocab["base"].map(
        lambda code: code[:7] if "d_" in code else ""
    )

    vocab_lookup = vocab.copy().set_index(
        "base",
    )
    vocab_lookup.loc["[SEP]", :] = "[SEP]"

    icd_col = "previous_diagnoses"

    for vocab_type in vocab_lookup.columns:
        print(vocab_type)

        save_path = dataset_path.parent.joinpath(f"{mimic_version}_{vocab_type}")
        save_path.mkdir(parents=True, exist_ok=True)

        save_path_full = dataset_path.parent.joinpath(
            f"{mimic_version}_{vocab_type}_full"
        )
        save_path.mkdir(parents=True, exist_ok=True)
        save_path_full.mkdir(parents=True, exist_ok=True)

        vocab_new = vocab[vocab_type].copy()
        vocab_new = vocab_new[vocab_new != ""].drop_duplicates()

        vocab_new.to_csv(save_path.joinpath("vocab.csv"), index=False, header=None)
        vocab_new.to_csv(save_path_full.joinpath("vocab.csv"), index=False, header=None)

        for name, table in [
            ["train.csv", train_base],
            ["val.csv", val_base],
            ["test.csv", test_base],
        ]:
            table_new = table.copy()
            table_new[icd_col] = table[icd_col].map(
                lambda codes: re.sub(
                    " +",
                    " ",
                    " ".join(
                        [vocab_lookup.loc[code, vocab_type] for code in codes.split()]
                    ).lstrip(),
                )
            )

            table_new.to_csv(save_path_full.joinpath(name), index=False)
            diag_empty = table_new[icd_col].map(
                lambda codes: set(codes) == set("[SEP] ") or len(codes) <= 5
            )

            table_new[~diag_empty].to_csv(save_path.joinpath(name), index=False)

    return vocab_lookup


if __name__ == "__main__":
    test = create_dataset_variations()

# %%
