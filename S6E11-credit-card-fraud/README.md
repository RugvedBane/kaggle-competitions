# S6E11: Credit Card Fraud Detection

**Kaggle Playground Series - Season 6, Episode 11**

[Competition](https://www.kaggle.com/competitions/playground-series-s6e11) · [Solution Notebook](./kwest_playground_series_s6e11.py)

## Overview

This competition focused on detecting fraudulent credit card transactions using tabular machine learning.

I started with a manually developed baseline and then used **Kwest**, my personal Kaggle AI agent built with LangChain and LangGraph, to conduct controlled experiments and improve model performance.

The experimentation process focused on feature engineering, encoding techniques, and model hyperparameter optimization.

## Results

| Experiment | Public AUC | Private AUC |
|---|---:|---:|
| Manual Baseline | 0.94579 | 0.94181 |
| Kwest-assisted Experiments | **0.94765** | **0.94397** |

**Final Standing:** 2283 / 3769

### Score Improvement

| Metric | Improvement |
|---|---:|
| Public AUC | +0.00186 |
| Private AUC | +0.00216 |

## Approach

### 1. Manual Baseline

Started by independently developing a baseline solution before introducing Kwest into the workflow.

- Established an initial performance benchmark.
- Public AUC: 0.94579
- Private AUC: 0.94181

### 2. Kwest-Assisted Experimentation

Used Kwest to conduct controlled experiments, evaluate different approaches, and compare results against previous experiments.

Key experimentation areas:

- **Feature Engineering:** Explored additional features to capture patterns in transaction data.
- **Digit-Based Features:** Experimented with digit keys to extract additional information from numerical features.
- **Target Encoding:** Tested target encoding and triple target encoding to capture relationships between categorical features and the target.
- **Model Optimization:** Experimented with model hyperparameters to improve predictive performance.

Each experiment was evaluated against previous results to identify improvements and retain promising changes.

### 3. Final Results

The experimentation process resulted in:

- Public AUC: 0.94765
- Private AUC: 0.94397
- Final Standing: 2283 / 3769

Both public and private scores improved over the original manual baseline.

## Key Takeaways

- Establishing a reliable manual baseline provides a useful benchmark for experimentation.
- Controlled experiments help identify which changes actually improve performance.
- Feature engineering and encoding strategies can provide meaningful improvements in tabular classification.
- Public leaderboard improvements do not always translate proportionally to private leaderboard performance.
- AI agents can support iterative experimentation and organize the model development workflow.

---

**Tools & Technologies:** Python, Pandas, NumPy, Scikit-learn, LightGBM, XGBoost, CatBoost, LangChain, LangGraph

**Experimentation Agent:** [Kwest](https://github.com/RugvedBane/Kwest)