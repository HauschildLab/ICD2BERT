# %%
from const import root_dir
import torch
from transformers import BertForMaskedLM, BertTokenizer
from pathlib import Path
from typing import List
import pandas as pd
import numpy as np
from gensim.models.doc2vec import Doc2Vec


class BertEncoder:
    def __init__(
        self,
        bert_path: Path,
        use_cls: bool = True,
        device=None,
    ) -> None:
        if device:
            self.device = device
        else:
            self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.bert = BertForMaskedLM.from_pretrained(bert_path).to(self.device)
        self.bert.eval()
        self.tokenizer = BertTokenizer.from_pretrained(
            bert_path.parent.joinpath("tokenizer")
        )
        self.use_cls = use_cls
        self.vocab = set(self.tokenizer.vocab)
        self.vocab.add("[SEP]")

    def encode(self, uid_str: List[str], batch_size=16):
        batch_position = 0

        results = []

        while batch_position < len(uid_str):
            batch = uid_str[batch_position : batch_position + batch_size]
            batch = [
                " ".join(token for token in text.split() if token in self.vocab)
                for text in batch
            ]
            inputs = self.tokenizer(
                batch,
                return_tensors="pt",
                truncation=True,
                padding=True,
                max_length=512,
            ).to(self.device)

            with torch.no_grad():
                outputs = self.bert(**inputs, output_hidden_states=True)

            if self.use_cls:
                batch_embeding = outputs.hidden_states[-1][:, 0, :].cpu()
            else:
                batch_embeding = torch.sum(outputs.hidden_states[-1], dim=1).cpu()
                lengths = list(map(lambda x: max(len(x.split()), 1), batch))
                batch_embeding = batch_embeding / torch.Tensor(lengths)[:, None]
            results.append(batch_embeding)
            batch_position += batch_size
        return pd.DataFrame(torch.vstack(results))


class Pat2VecEncoder:
    def __init__(self, path="", only_d_10=False) -> None:
        self.pat2vec_model = Doc2Vec.load(path)
        self.only_d_10 = only_d_10

    def encode(self, uid_str: List[str]):
        if type(uid_str) == str:
            uid_str = [uid_str]

        icds = []

        for val in uid_str:
            codes = val.split(" ")
            if self.only_d_10:
                diag_10 = filter(lambda x: "d_10_" in x, codes)
            else:
                diag_10 = codes
            # icd = map(lambda x: x.replace("d_10_", ""), diag_10)
            icds.append(diag_10)

        embeddings = torch.Tensor(
            np.array([self.pat2vec_model.infer_vector(val) for val in icds])
        )
        return pd.DataFrame(embeddings)


class CategoricalEncoder:
    def __init__(self, categories_path=None) -> None:
        datapath = (
            categories_path
            if categories_path is not None
            else root_dir.joinpath(
                "data", "models", "categorical", "icd_categories.csv"
            )
        )
        self.data = pd.read_csv(datapath)
        self.categories = []
        self.translator = {}
        for _, row in self.data.iterrows():
            category = f"{row['start']}-{row['end']}"
            self.categories.append(category)

            letter = row["start"][0]
            start_num = int(row["start"][1:])
            end_num = int(row["end"][1:])

            for i in range(start_num, end_num + 1):
                self.translator[(letter, i)] = category

    def to_int(self, code):
        try:
            return int(code[6:8])
        except:
            try:
                return int(code[6])
            except:
                return -1

    def encode(self, text: List[str]) -> pd.DataFrame:
        results = pd.DataFrame(
            np.zeros((len(text), len(self.data)), dtype=int),
            columns=self.categories,
        )
        for i, sentence in enumerate(text):
            codes = set()
            words = list(filter(lambda x: x.startswith("d_10_"), sentence.split()))
            letters = list(map(lambda x: x[5], words))
            numbers = list(map(lambda x: self.to_int(x), words))
            for letter, number in zip(letters, numbers):
                codes.add(self.translator.get((letter, number)))

            if None in codes:
                codes.remove(None)
            results.loc[i, list(codes)] = 1

        return results


if __name__ == "__main__":

    # encoder = BertEncoder(root_dir.joinpath("data", "models", "icbert_240", "final"))
    encoder = CategoricalEncoder()
    res = encoder.encode(
        [
            "d_10_T1404 d_10_I82532 d_10_Z7901 d_10_Z86711 d_10_S0628 d_10_I872 d_10_F329 d_10_E669 d_10_Z6834 d_10_Z590 ",
            "p_09_5122 d_09_57400 d_09_V6441 d_09_78829 d_09_53081 ",
            "",
        ],
    )
    print(res)

# %%
