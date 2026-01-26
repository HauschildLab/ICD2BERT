# %%
from pathlib import Path

dataset_variations = [
    variation.name for variation in Path("../../../data/datasets/EHRSHOT").iterdir()
]


array = "\n".join(
    [
        f"python src/encode_datasets.py --dataset EHRSHOT --variation {variation} --model categorical_v2"
        for variation in dataset_variations
    ]
)

with open("ehrshot.sh", "w") as f:
    f.write(array)
