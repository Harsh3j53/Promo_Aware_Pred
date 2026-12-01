# Promotion-Aware Demand Forecasting and Inventory Planning for FMCG Retail

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Harsh3j53/Promo_Aware_Pred/blob/main/Promo_model_revised.ipynb)

Course project, *Advanced Machine Learning for Business Transformation*, Goa Institute of Management (PGDM Big Data Analytics).
Authors: Syed Mohammad Yasoob, Harsh Sadanand Poojary, Avinash Dwivedi.

## What this project does

Grocery demand jumps on some promotion days. If a store does not expect this, it runs out of stock; if it over-orders, it holds excess stock.
This project asks: **does adding promotion information to machine-learning sales forecasts improve accuracy, and does that help replenishment decisions?**

Using the public Kaggle *Store Sales - Time Series Forecasting* (Favorita, Ecuador) data, the notebook:

1. audits the data and chooses a scope (8 grocery families, 15 stores, from 2014-04-01);
2. builds leakage-safe features for a **7-day-ahead forecast** (forecast origin *t*, target day *T = t + 7*) and lists exactly which days each feature uses;
3. compares a seasonal-naive baseline ("same weekday last week"), Linear Regression and XGBoost, each **with and without promotion features**
   (set A = no promotion information, set B = planned promotions known in advance, set C = promotion information known only up to the forecast origin);
4. evaluates on a chronological 28-day holdout, on **12 frozen 28-day windows**, and with a **paired bootstrap** over stores and time blocks;
5. runs an assumption-based **inventory simulation** (lead times 1, 3, 7 days; safety stock 0, 10, 20%) with a common starting stock,
   vintage-correct forecasts (a separate 8-day-ahead model for day *t+8*), and end-of-horizon stock and on-order reported.

The study is **predictive, not causal**.

## Main findings (seed 42)

| Model (holdout, 28 days) | Promotion features | MAE | RMSE | WAPE (%) |
|---|---|---|---|---|
| Seasonal naive | - | 338.0 | 689.6 | 16.9 |
| Linear Regression | No (A) | 297.1 | 596.9 | 14.8 |
| Linear Regression | Yes (B) | 311.1 | 593.4 | 15.5 |
| XGBoost | No (A) | 294.5 | 673.2 | 14.7 |
| XGBoost | Yes (B) | **244.0** | **505.5** | **12.2** |
| XGBoost | Origin only (C) | 263.8 | 540.9 | 13.2 |

* **Strong single-period gain, weak consistency.** On the holdout, promotion features cut XGBoost's WAPE from 14.7% to 12.2%, but over 12 earlier windows
  they were better in only 5 (mean difference +0.1 points, 95% range -0.5 to +0.7). Using only promotion information known at the forecast origin (set C) did not help on average.
* Most of XGBoost's advantage over the seasonal-naive baseline (about 6 points across windows) is present without promotion features.
* **Simulation (scenario results, no costs assumed):** versus the same model without promotion features, the promotion-aware forecast has about 56% to 79% fewer missed sales
  for 6% to 8% more average stock in hand; versus the naive baseline, the end stock position (in hand plus on order) is only about 2% to 3% lower.

See the paper for details, tables and limitations.

## Repository contents

```
Promo_model_revised.ipynb   the whole study, run top to bottom
README.md                   this file
requirements.txt            package versions used (written by the notebook)
data/                       NOT included: put the three Kaggle files here (see below)
outputs/                    result tables, figures, logs (written by the notebook)
```

Files written to `outputs/`:

| File | Content |
|---|---|
| `results_holdout_models.csv` | holdout MAE, RMSE, WAPE (overall and by promotion level) |
| `results_rolling_windows.csv` | WAPE for the 12 frozen windows |
| `results_bootstrap.csv` | paired bootstrap differences with 95% ranges |
| `results_inventory_simulation.csv` | simulation results for all 27 scenario-policy rows |
| `results_simulation_comparison.csv` | percentage comparisons and break-even ratios |
| `forecast_vintages_holdout.csv` | every holdout forecast with origin date, target date and horizon (7 and 8 days) |
| `simulation_daily_log.csv` | daily simulation decisions for every series and scenario |
| `split_ids.csv` | train / validation / holdout membership of every observation |
| `timestamp_audit_h7.csv` | which days each feature uses relative to the forecast origin |
| `feature_importance.csv` | XGBoost feature importance (set B) |
| `run_manifest.json` | package versions, seed, scope, split dates, window dates, model settings |
| `fig_*.png` | figures used in the paper |

## How to run

### 1. Get the data (not redistributed)
The data are subject to the Kaggle competition rules. Accept them at
<https://www.kaggle.com/competitions/store-sales-time-series-forecasting/data>, then download
**`train.csv`, `stores.csv` and `holidays_events.csv`** into a folder named `data/`
(the notebook can also try the Kaggle API if `kaggle.json` is set up). The other files (`oil.csv`, `transactions.csv`, `test.csv`) are not used.

### 2a. Google Colab
1. Click the *Open in Colab* badge above (or upload the notebook).
2. Put the three data files in `MyDrive/promo_forecasting/data/`.
3. *Runtime > Run all*. Google Drive is mounted automatically and outputs go to `MyDrive/promo_forecasting/outputs/`.

### 2b. Local Jupyter
```bash
pip install -r requirements.txt     # numpy, pandas, scikit-learn, xgboost, pyarrow, matplotlib
jupyter notebook Promo_model_revised.ipynb   # run from the folder that contains data/
```
Then *Restart & Run All*. Set the environment variable `PROMO_BASE` to use a different working folder.

Expected run time: a few minutes on a standard CPU (about 3 minutes in our test; longer on a free Colab runtime).

## Reproducibility notes

* Random seed 42 everywhere. The 15 stores are drawn with this seed and are printed and checked in the notebook.
* Exact package versions are written to `requirements.txt` and `outputs/run_manifest.json`. Our reported run used Python 3.13, pandas 2.2.3, scikit-learn 1.6.1 and XGBoost 3.4.1.
  Different library versions can change the last decimal of some results; quote numbers from your own run.
* The holdout (last 28 days) is used once for the final comparison; models are not tuned.

## Key assumptions and limitations

* Planned promotion counts for the target day are assumed known when the forecast is made (feature set B); set C tests the stricter case.
* Sales are not unconstrained demand (stock-outs can censor them; the data have no stock-out indicator).
* The promotion field is a count of promoted items, not discount depth.
* The simulation uses a simple order-up-to rule, assumed lead times and safety stock, lost sales, no capacity limits and **no costs**; its results are scenario results, not cost savings.
* One 28-day holdout, 8 families and 15 stores; the bootstrap rests on few stores and time blocks.

## AI use

An AI assistant (Claude, Anthropic) was used for workflow planning, writing and debugging code, explaining results, and drafting text.
The authors ran all code and reviewed the outputs.

## Data source

Corporación Favorita, *Store Sales - Time Series Forecasting*, Kaggle competition dataset.
