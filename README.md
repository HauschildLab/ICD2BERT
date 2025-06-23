# ICBERT

## Getting Started

Create a Python virtual environment and install the packages from the [requirements.txt](./requirements.txt) file

```bash
python -m venv venv
source ./venv/bin/activate
pip install -r requirements.txt
```

Download the MIMIC-IV dataset from [PysioNet](https://physionet.org/content/mimiciv/2.2/). The paper uses version 2.2 of the dataset.
Insert the dataset into the mimic-iv folder at [./data/mimic-iv](./data/mimic-iv/)

The full dataset is not required to reproduce the results from the paper but only the following files:

* <a href="https://physionet.org/content/mimiciv/2.2/hosp/admissions.csv.gz" target="_blank">admissions.csv.gz</a>
* <a href="https://physionet.org/content/mimiciv/2.2/hosp/diagnoses_icd.csv.gz" target="_blank">diagnoses_icd.csv.gz</a>
* <a href="https://physionet.org/content/mimiciv/2.2/hosp/procedures_icd.csv.gz" target="_blank">procedures_icd.csv.gz</a>
* <a href="https://physionet.org/content/mimiciv/2.2/hosp/d_icd_diagnoses.csv.gz" target="_blank">d_icd_diagnoses.csv.gz</a>
* <a href="https://physionet.org/content/mimiciv/2.2/hosp/d_icd_procedures.csv.gz" target="_blank">d_icd_procedures.csv.gz</a>

These files should be placed in [./data/mimic-iv/hosp](./data/mimic-iv/hosp/)