# %%
from const import root_dir
import torch
from transformers import BertForMaskedLM, BertTokenizer
from pathlib import Path
from typing import List
import pandas as pd

class BertEncoder:
    def __init__(
        self,
        bert_path: Path,
        use_cls: bool = True,
        device = None,
    ) -> None:
        if device:
            self.device = device
        else:
            self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.bert = BertForMaskedLM.from_pretrained(bert_path).to(self.device)
        self.bert.eval()
        self.tokenizer = BertTokenizer.from_pretrained(bert_path.parent.joinpath("tokenizer"))
        self.use_cls = use_cls
        self.vocab = {x for x in self.tokenizer.vocab}
        self.vocab.add("[SEP]")

    def encode(self, uid_str: List[str], batch_size=16):
        batch_position = 0

        results = []

        while batch_position < len(uid_str):
            batch = uid_str[batch_position : batch_position + batch_size]
            batch = [" ".join(token for token in text.split() if token in self.vocab) for text in batch]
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
