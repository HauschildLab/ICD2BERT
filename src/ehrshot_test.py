# %%
import json
from const import root_dir

for name in ['lab_thrombocytopenia', 'lab_hyperkalemia', 'lab_hypoglycemia', 'lab_hyponatremia', 'lab_anemia']:

    with open(
        root_dir.joinpath(
            "data", "EHRSHOT_ASSETS", "benchmark", name, "all_shots_data.json"
        ),
        "r",
    ) as f:
        all_shots_data = json.load(f)

    print(name)
    print(set(all_shots_data[name]['-1']['0']['label_values_train_k']))