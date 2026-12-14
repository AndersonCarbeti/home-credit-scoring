# Data

## Source

| | |
|---|---|
| Dataset | [Home Credit Default Risk](https://www.kaggle.com/competitions/home-credit-default-risk/data) (Kaggle competition, 2018) |
| Publisher | Home Credit Group |
| License | Governed by the [competition rules](https://www.kaggle.com/competitions/home-credit-default-risk/rules), which you accept before downloading. They **do not allow redistributing** the data |
| Content | 8 CSV files, 2.7 GB uncompressed: 307,511 labelled loan applications and their history with Home Credit and other institutions |

Because of the competition rules, **no Kaggle data is versioned in this repository**: not the raw files, not the features built from them, not the demo clients. Download the data once, then rebuild everything with the scripts.

## Download

1. Create a Kaggle account, open the [competition page](https://www.kaggle.com/competitions/home-credit-default-risk/rules) and accept the rules.
2. Create an API token (Kaggle > Settings > API > Create New Token) and save it as `~/.kaggle/kaggle.json`.
3. From the repository root:

```bash
pip install kaggle
kaggle competitions download -c home-credit-default-risk -p data/raw
unzip data/raw/home-credit-default-risk.zip -d data/raw
```

Alternatively, use the "Download All" button of the competition page and extract the zip into `data/raw/`.

## Files

| File | Rows | Content |
|---|---:|---|
| `application_train.csv` | 307,511 | One loan application per client, with `TARGET` (1 = payment difficulties) |
| `application_test.csv` | 48,744 | Same, without `TARGET` (Kaggle test set, not used for evaluation) |
| `bureau.csv` | 1,716,428 | Credits of the client at other institutions |
| `bureau_balance.csv` | 27,299,925 | Monthly status of those credits |
| `previous_application.csv` | 1,670,214 | Previous applications at Home Credit |
| `POS_CASH_balance.csv` | 10,001,358 | Monthly balance of previous point-of-sale and cash loans |
| `installments_payments.csv` | 13,605,401 | Repayment history of previous loans |
| `credit_card_balance.csv` | 3,840,312 | Monthly balance of previous credit cards |
| `HomeCredit_columns_description.csv` | 219 | Description of the columns |

## Files written by the scripts (not versioned)

| File | Written by | Content |
|---|---|---|
| `processed/features.parquet` | `python -m src.home_credit.features` | 356,255 clients x 795 features (train and Kaggle test) |
| `processed/holdout.parquet` | `python -m src.home_credit.train` | The 20% holdout clients with their target and predicted probability |
| `processed/demo_clients.parquet` | `python -m src.home_credit.train` | 1,000 holdout clients, without target, used by the API `/clients` routes and the dashboard |
