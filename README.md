# kaggle-competitions

Notebooks and write-ups from my Kaggle competitions. Each folder covers one competition with a README, EDA, and modeling notebook.

Kaggle profile: [kaggle.com/rugvedbane](https://www.kaggle.com/rugvedbane)

---

## Competitions

| Season | Competition | Score | Rank | Notes |
|---|---|---|---|---|
| [S6E5](./s6e5-f1-pit-stops/) | F1 Pit Stop Prediction | 0.94793 AUC | Top 55% | First competition |
| [S6E6](./s6e6-stellar-classification/) | Stellar Classification | 0.95548 AUC | Top 71% | XGBoost + early stopping |
| [S6E8](./s6e8-smartphone-addiction/) | Smartphone Addiction | 0.96602 AUC | Top 44% | Optuna + 13 FE features · Bronze Medal |
| [S6E9](./S6E9-electric-vehicle-purchases/) | Electric Vehicle Purchases | 0.94590 AUC | Top 37% | LightGBM + feature engineering |
| [S6E11](./S6E11-credit-card-fraud/) | Credit Card Fraud Detection | 0.94397 AUC | 2283/3769 | Kwest-assisted experiments · Feature engineering + encoding |

---

## How This Repo Is Organized

Each folder follows the same structure:

```text
s6eX-competition-name/
├── README.md          # Approach, feature engineering, score breakdown
├── eda.ipynb          # Exploratory data analysis
└── modeling.ipynb     # Preprocessing, modeling, and submission
```

Some competitions may use a different structure depending on the workflow and experiments involved.

---

## Stack Used Across Competitions

`Python` · `XGBoost` · `LightGBM` · `CatBoost` · `Optuna` · `scikit-learn` · `pandas` · `seaborn`